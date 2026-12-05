# -*- coding: utf-8 -*-
"""src/core/engine.py 的单元测试：EquiQuantEngine 的端到端调优循环。

外部环节（AQT 子进程、量化器、vLLM、AISBench）全部替换成假对象，
只验证引擎自身的流程控制：收敛判定、自适应步长、MO 重求解、warmup 重试、产物归档。
"""
import json
import os
import re
import types

import pytest

from src.core import engine as engine_module
from src.core.engine import QUANT_CONFIG_NAME, EquiQuantEngine
from src.utils.shell import ShellRunner


TARGET = {"target_accuracy": 70.0, "tolerance_ratio": 0.01}  # 合格区间 [69.3, 70.7]
PASSING_RESULTS = {"ceval": 70.0}


def make_config(tmp_path, **overrides):
    config = {
        "base_model_path": str(tmp_path / "model"),
        "workspace": {
            "base_dir": str(tmp_path),
            "current_run_dir": "current_run",
            "best_weights_dir": "best_weights",
            "quant_weights_dir": "quantized_weights",
        },
        "evaluation": {"tolerance_ratio": 0.01, "datasets": {"ceval": TARGET}},
        "strategy": {"initial_fallback_layers": ["lm_head"]},
        "tuning_strategy": {"initial_layer_configs": [], "upgrade_schemes": []},
        "disable_names": ["lm_head"],
        "quantization_tool": "msmodelslim",
        "quantization": {"visible_devices": "0"},
        "vllm_server": {"host": "localhost", "port": 1234, "args": {"served-model-name": "model"}},
        "aqt": {"sensitivity_method": "mse", "quant_data_path": "/data/calib.jsonl"},
    }
    config.update(overrides)
    return config


class Harness:
    """替换 engine 依赖的全部外部环节，并记录每次调用。"""

    def __init__(self, monkeypatch):
        # 每次 aqt_tool.run() 写入 schema 的内容；None 表示 launch 子进程失败（不产出 schema）。
        # 列表用完后默认每轮写入 {"trial": n}，即每轮配置都不同。
        self.schema_plans = []
        self.bench_results = []        # 每次 bencher.run() 的返回值，用完后返回 {}
        self.warmup_flags = []         # 每次 bencher 的 last_warmup_failed，默认 False
        self.server_start_results = [] # 每次 server.start() 的返回值，默认 True
        self.re_solve_results = []     # 每次 resolve_with_higher_budget() 的返回值，默认 True
        self.quantization_fails = False
        # 引擎的调优循环没有最大轮数上限（靠 AQT 产出相同配置或失败来停止）。
        # 假 AQT 在运行这么多次之后返回失败，避免用例忘了安排"停止条件"时无限循环。
        self.max_trials = 12

        self.aqt_commands = []
        self.quantizer_kwargs = []
        self.quant_run_calls = 0
        self.server_kwargs = []
        self.server_starts = 0
        self.server_stops = 0
        self.bencher_kwargs = []
        self.bench_calls = []
        self.early_stop_fns = []
        self.upgrade_ks = []
        self.re_solve_calls = 0
        self.compute_calls = []
        harness = self

        class FakeQuantizer:
            def __init__(self, **kwargs):
                harness.quantizer_kwargs.append(kwargs)
                self.output_weights_path = kwargs["output_weights_path"]
                self.output_config_path = kwargs["output_config_path"]
                # 量化配置由 schema_re 决定，模拟真实量化器"构造时即写出配置文件"的行为
                with open(kwargs["hybrid_quant_schema_re_path"], "r", encoding="utf-8") as f:
                    schema_re = f.read()
                with open(self.output_config_path, "w", encoding="utf-8") as f:
                    f.write("quant config derived from " + schema_re)

            def run(self):
                harness.quant_run_calls += 1
                if harness.quantization_fails:
                    return None
                os.makedirs(self.output_weights_path, exist_ok=True)
                with open(os.path.join(self.output_weights_path, "weight.bin"), "wb") as f:
                    f.write(b"w")
                return self.output_weights_path

        class FakeServer:
            def __init__(self, model_path, server_config, log_file_path, cwd=None):
                harness.server_kwargs.append(
                    {"model_path": model_path, "server_config": server_config,
                     "log_file_path": log_file_path, "cwd": cwd}
                )
                self.process = types.SimpleNamespace(process=None)

            def start(self):
                harness.server_starts += 1
                ok = harness.server_start_results.pop(0) if harness.server_start_results else True
                self.process.process = object() if ok else None
                return ok

            def stop(self):
                harness.server_stops += 1
                self.process.process = None

        class FakeBencher:
            def __init__(self, **kwargs):
                harness.bencher_kwargs.append(kwargs)
                self.last_warmup_failed = harness.warmup_flags.pop(0) if harness.warmup_flags else False

            def run(self, early_stop_fn=None):
                harness.bench_calls.append(early_stop_fn)
                results = harness.bench_results.pop(0) if harness.bench_results else {}
                return dict(results)

        def fake_run_cmd(cmd, timeout=None, log_path=None, cwd=None):
            harness.aqt_commands.append(cmd)
            match = re.search(r"--hybrid-quant-schema-re-path\s+(\S+)", cmd)
            re_path = match.group(1).strip("'\"")
            schema_path = re_path[: -len("_re.json")] + ".json"
            if len(harness.aqt_commands) > harness.max_trials:
                return False, "", ""            # 超过保护轮数：模拟 AQT 子进程失败
            plan = harness.schema_plans.pop(0) if harness.schema_plans else {"trial": len(harness.aqt_commands)}
            if plan is None:
                return False, "launch failed\n", ""
            content = json.dumps(plan)
            for path in (schema_path, re_path):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(content)
            return True, "", ""

        self.FakeQuantizer = FakeQuantizer
        self.FakeServer = FakeServer
        self.FakeBencher = FakeBencher

        monkeypatch.setattr(engine_module, "VllmServer", FakeServer)
        monkeypatch.setattr(engine_module, "AisBencher", FakeBencher)
        monkeypatch.setitem(engine_module.QUANTIZER_MAPPING, "msmodelslim", FakeQuantizer)
        monkeypatch.setattr(ShellRunner, "run_cmd", staticmethod(fake_run_cmd))


@pytest.fixture
def harness(monkeypatch):
    return Harness(monkeypatch)


def build_engine(tmp_path, **overrides):
    """创建引擎，并预先放好敏感度分数文件（跳过 Step 0）。"""
    engine = EquiQuantEngine(make_config(tmp_path, **overrides))
    write_scores(engine, {"model.layers.0.self_attn.o_proj": {"score4": 0.9, "score8": 0.1}})
    return engine


def write_scores(engine, scores):
    os.makedirs(os.path.dirname(engine.aqt_tool.sensitivity_scores_save_path), exist_ok=True)
    with open(engine.aqt_tool.sensitivity_scores_save_path, "w", encoding="utf-8") as f:
        json.dump(scores, f)


def stub_upgrades(engine, harness):
    engine.aqt_tool.apply_upgrades = harness.upgrade_ks.append


def stub_re_solve(engine, harness):
    def resolve():
        harness.re_solve_calls += 1
        return harness.re_solve_results.pop(0) if harness.re_solve_results else True

    engine.aqt_tool.resolve_with_higher_budget = resolve


def archive_dirs(engine):
    best_dir = os.path.join(engine.workspace["base_dir"], engine.workspace["best_weights_dir"])
    return sorted(
        d for d in os.listdir(best_dir)
        if os.path.isdir(os.path.join(best_dir, d))
    ) if os.path.isdir(best_dir) else []


class TestInit:
    def test_state_is_initialized_from_config(self, tmp_path, harness):
        engine = EquiQuantEngine(make_config(tmp_path))

        assert engine.strategy.current_fallback == ["lm_head"]
        assert engine.target_accuracies == {"ceval": TARGET}
        assert engine.last_results is None
        assert engine.run_id == 0
        assert engine.quantized_model_path == ""
        assert engine.quantization_tool == "msmodelslim"
        assert engine.aqt_tool.config["disabled_layers"] == ["lm_head"]

    def test_dataset_tolerance_defaults_to_global_tolerance(self, tmp_path, harness):
        engine = EquiQuantEngine(make_config(
            tmp_path,
            evaluation={"tolerance_ratio": 0.05, "datasets": {"ceval": {"target_accuracy": 70.0}}},
        ))

        assert engine.target_accuracies["ceval"] == {"target_accuracy": 70.0, "tolerance_ratio": 0.05}

    def test_modeloptimizer_switches_to_msmodelslim_and_aumann_shapley(self, tmp_path, harness, eq_log):
        engine = EquiQuantEngine(make_config(tmp_path, quantization_tool="modeloptimizer"))

        assert engine.quantization_tool == "msmodelslim"
        assert engine.aqt_config["sensitivity_method"] == "aumann_shapley"
        assert any("modeloptimizer" in r.getMessage() and "msmodelslim" in r.getMessage()
                   for r in eq_log.records)

    def test_aqt_tool_paths_are_under_the_workspace(self, tmp_path, harness):
        engine = EquiQuantEngine(make_config(tmp_path))
        results_dir = os.path.join(str(tmp_path), "aqt_results")

        assert engine.aqt_tool.results_root == results_dir
        assert engine.aqt_tool.sensitivity_scores_save_path == os.path.join(
            results_dir, "minmax", "sensitivity_scores.json"
        )
        assert os.path.isfile(engine.aqt_tool.initial_configs_rules_path)


class TestAssessment:
    def test_assess_results_status_per_dataset(self, tmp_path, harness):
        engine = build_engine(tmp_path, evaluation={
            "tolerance_ratio": 0.01,
            "datasets": {
                "low": {"target_accuracy": 70.0},
                "ok": {"target_accuracy": 70.0},
                "high": {"target_accuracy": 70.0},
                "missing": {"target_accuracy": 70.0},
            },
        })

        status = engine._assess_results({"low": 69.29, "ok": 69.3, "high": 70.71})

        assert status == {"low": "low", "ok": "ok", "high": "high", "missing": "missing"}

    def test_assess_results_with_empty_results(self, tmp_path, harness):
        engine = build_engine(tmp_path)

        assert engine._assess_results(None) == {"ceval": "missing"}
        assert engine._assess_results({}) == {"ceval": "missing"}

    def test_calculate_bounds_matches_strategy(self, tmp_path, harness):
        engine = build_engine(tmp_path)

        assert engine._calculate_bounds(TARGET) == pytest.approx((69.3, 70.7))
        assert engine._calculate_bounds(50.0) == pytest.approx((49.5, 50.5))
        with pytest.raises(ValueError):
            engine._calculate_bounds({"tolerance_ratio": 0.01})


class TestReadQuantPlan:
    def test_plan_is_the_raw_bytes_of_both_inputs(self, tmp_path, harness):
        engine = build_engine(tmp_path)
        schema = tmp_path / "schema_re.json"
        quant_config = tmp_path / "quant.yaml"
        schema.write_bytes(b'{"a": 1}')
        quant_config.write_bytes(b"w_bit: 8")

        assert engine._read_quant_plan(str(schema), str(quant_config)) == (b'{"a": 1}', b"w_bit: 8")

    def test_missing_files_are_empty_bytes(self, tmp_path, harness):
        engine = build_engine(tmp_path)
        schema = tmp_path / "schema_re.json"
        schema.write_bytes(b"{}")

        assert engine._read_quant_plan(str(schema), str(tmp_path / "missing.yaml")) == (b"{}", b"")
        assert engine._read_quant_plan(None, None) == (b"", b"")


class TestPersistSuccessfulRun:
    def test_archives_weight_directory_config_and_metrics(self, tmp_path, harness):
        engine = build_engine(tmp_path)
        engine.run_id = 3
        engine.last_results = PASSING_RESULTS
        weights = tmp_path / "quantized_weights"
        weights.mkdir()
        (weights / "weight.bin").write_bytes(b"w")
        quant_config = tmp_path / QUANT_CONFIG_NAME["msmodelslim"]
        quant_config.write_text("w_bit: 4", encoding="utf-8")

        engine._persist_successful_run(str(weights), str(quant_config))

        [archive_name] = archive_dirs(engine)
        assert archive_name.startswith("trial_003_")
        archive_dir = os.path.join(tmp_path, "best_weights", archive_name)
        assert os.path.isfile(os.path.join(archive_dir, "quantized_weights", "weight.bin"))
        assert os.path.isfile(os.path.join(archive_dir, QUANT_CONFIG_NAME["msmodelslim"]))
        with open(os.path.join(archive_dir, "metrics.json"), "r", encoding="utf-8") as f:
            metadata = json.load(f)
        assert metadata["run_id"] == 3
        assert metadata["fallback_layers"] == ["lm_head"]
        assert metadata["results"] == PASSING_RESULTS
        assert metadata["targets"] == {"ceval": TARGET}
        assert "timestamp" in metadata

    def test_archives_single_weight_file(self, tmp_path, harness):
        engine = build_engine(tmp_path)
        engine.run_id = 1
        weight_file = tmp_path / "model.safetensors"
        weight_file.write_bytes(b"w")

        engine._persist_successful_run(str(weight_file), str(tmp_path / "missing.yaml"))

        [archive_name] = archive_dirs(engine)
        archive_dir = os.path.join(tmp_path, "best_weights", archive_name)
        assert os.path.isfile(os.path.join(archive_dir, "model.safetensors"))
        assert os.path.isfile(os.path.join(archive_dir, "metrics.json"))

    def test_missing_weights_are_reported_but_metadata_is_written(self, tmp_path, harness, eq_log):
        engine = build_engine(tmp_path)
        engine.run_id = 1

        engine._persist_successful_run(str(tmp_path / "no_such_weights"), str(tmp_path / "no_such.yaml"))

        [archive_name] = archive_dirs(engine)
        assert os.path.isfile(os.path.join(tmp_path, "best_weights", archive_name, "metrics.json"))
        assert any("does not exist" in r.getMessage() for r in eq_log.records)


class TestRunWithAqt:
    def test_pass_on_first_trial_archives_artifacts(self, tmp_path, harness):
        harness.bench_results = [PASSING_RESULTS]
        engine = build_engine(tmp_path)
        stub_upgrades(engine, harness)

        engine.run()

        assert engine.run_id == 1
        assert engine.last_results == PASSING_RESULTS
        assert len(archive_dirs(engine)) == 1
        assert harness.upgrade_ks == []               # 首轮达标，不需要回退
        assert harness.quant_run_calls == 1
        assert harness.server_starts == 1
        assert harness.server_stops == 1               # finally 中停掉 vLLM
        current_run_dir = os.path.join(str(tmp_path), "current_run")
        assert harness.server_kwargs == [{
            "model_path": os.path.join(current_run_dir, "quantized_weights"),
            "server_config": engine.config["vllm_server"],
            "log_file_path": os.path.join(current_run_dir, "vllm_server.log"),
            "cwd": str(tmp_path),
        }]
        assert harness.bencher_kwargs == [{
            "eval_config": engine.evaluation_config,
            "server_config": engine.config["vllm_server"],
            "quantized_model_path": os.path.join(current_run_dir, "quantized_weights"),
            "current_run_dir": current_run_dir,
            "run_id": 1,
            "child_cwd": str(tmp_path),
        }]
        quantizer_kwargs = harness.quantizer_kwargs[0]
        assert quantizer_kwargs["quant_config"] == engine.config["quantization"]
        assert quantizer_kwargs["fallback_layers"] == ["lm_head"]
        assert quantizer_kwargs["output_config_path"] == os.path.join(
            current_run_dir, "generated_modelslim_config.yaml"
        )
        assert quantizer_kwargs["output_weights_path"] == os.path.join(
            current_run_dir, "quantized_weights"
        )
        assert quantizer_kwargs["hybrid_quant_schema_path"].endswith("hybrid_quant_schema.json")
        assert quantizer_kwargs["hybrid_quant_schema_re_path"].endswith("hybrid_quant_schema_re.json")
        assert quantizer_kwargs["quant_log_path"] == os.path.join(current_run_dir, "msmodelslim.log")

    def test_early_stop_fn_checks_the_accuracy_floor(self, tmp_path, harness):
        harness.bench_results = [PASSING_RESULTS]
        engine = build_engine(tmp_path)
        engine.run()
        early_stop_fn = harness.bench_calls[0]

        assert early_stop_fn("ceval", 69.3) is True
        assert early_stop_fn("ceval", 69.29) is False

    def test_aqt_subprocess_is_invoked_with_layer_state(self, tmp_path, harness):
        harness.bench_results = [PASSING_RESULTS]
        engine = build_engine(tmp_path)

        engine.run()

        [cmd] = harness.aqt_commands
        assert "python -m src.aqt.launch" in cmd
        assert "--layer-configs-path" in cmd and "layer_configs.json" in cmd
        assert "--initial-configs-rules-path" in cmd and "initial_configs_rules.json" in cmd
        assert f"run{1:03d}" in cmd
        schema_dir = os.path.join(str(tmp_path), "aqt_results", "run001")
        assert os.path.isfile(os.path.join(schema_dir, "hybrid_quant_schema.json"))
        assert os.path.isfile(os.path.join(schema_dir, "hybrid_quant_schema_re.json"))

    @pytest.mark.parametrize(
        ("accuracy", "expected_k"),
        [
            # 容差收紧到 0.01%（合格区间 [69.993, 70.007]），下面的精度都判为 low，
            # 而 gap = target - accuracy 仍然很小。取值均为二进制可精确表示的小数，避免浮点误差影响 int() 截断。
            (69.99, 1),      # gap=0.01    → int(5×0.2)=1，等于 min_step
            (69.96875, 3),   # gap=0.03125 → 5×0.625=3.125
            (69.9375, 6),    # gap=0.0625  → 5×1.25=6.25
            (69.875, 12),    # gap=0.125   → 5×2.5=12.5
            (69.5, 15),      # gap=0.5     → 50，被 max_step 截断
        ],
    )
    def test_adaptive_step_size_is_derived_from_the_gap(self, tmp_path, harness, accuracy, expected_k):
        harness.bench_results = [{"ceval": accuracy}, PASSING_RESULTS]
        engine = build_engine(tmp_path, evaluation={
            "tolerance_ratio": 0.0001, "datasets": {"ceval": {"target_accuracy": 70.0}}
        })
        stub_upgrades(engine, harness)

        engine.run()

        assert engine.run_id == 2
        assert harness.upgrade_ks == [expected_k]
        assert all(callable(early_stop_fn) for early_stop_fn in harness.bench_calls)

    def test_accuracy_is_compared_against_the_tolerance_band_not_the_target(self, tmp_path, harness):
        # 69.9 低于 target=70，但落在 ±1% 的合格区间内：视为达标，不再回退
        harness.bench_results = [{"ceval": 69.9}]
        engine = build_engine(tmp_path)
        stub_upgrades(engine, harness)

        engine.run()

        assert harness.upgrade_ks == []
        assert len(archive_dirs(engine)) == 1

    def test_adaptive_step_parameters_can_be_tuned(self, tmp_path, harness):
        harness.bench_results = [{"ceval": 69.0}, PASSING_RESULTS]
        engine = build_engine(tmp_path, aqt={
            "sensitivity_method": "mse", "base_layer_step": 2, "min_layer_step": 3,
            "max_layer_step": 4, "gap_threshold": 0.5,
        })
        stub_upgrades(engine, harness)

        engine.run()

        # gap=1.0，阈值 0.5 → 2×2=4
        assert harness.upgrade_ks == [4]

    def test_empty_results_use_the_default_step_and_never_pass(self, tmp_path, harness):
        harness.bench_results = [{}, PASSING_RESULTS]
        engine = build_engine(tmp_path)
        stub_upgrades(engine, harness)

        engine.run()

        # 没有任何数据集结果时 gap 取阈值本身 → k = base_layer_step
        assert harness.upgrade_ks == [5]
        assert engine.run_id == 2

    def test_accuracy_above_the_upper_bound_still_passes(self, tmp_path, harness):
        harness.bench_results = [{"ceval": 75.0}]
        engine = build_engine(tmp_path)
        stub_upgrades(engine, harness)

        engine.run()

        assert engine.run_id == 1
        assert harness.upgrade_ks == []
        assert len(archive_dirs(engine)) == 1

    def test_missing_dataset_result_fails_the_trial(self, tmp_path, harness):
        harness.bench_results = [{"other": 99.0}]
        harness.schema_plans = [{"plan": "a"}, None]   # 第 2 轮 AQT 失败，让循环停下
        engine = build_engine(tmp_path)
        stub_upgrades(engine, harness)

        engine.run()

        assert archive_dirs(engine) == []
        # 没评出目标数据集，gap 取阈值本身 → k = base_layer_step
        assert harness.upgrade_ks == [5]

    def test_identical_quant_plan_stops_the_loop_without_re_benchmarking(self, tmp_path, harness, eq_log):
        harness.bench_results = [{"ceval": 69.0}]
        harness.schema_plans = [{"same": True}, {"same": True}]
        engine = build_engine(tmp_path)
        stub_upgrades(engine, harness)

        engine.run()

        # 第 2 轮量化输入与第 1 轮完全相同：量化器被构造（写出配置）后即停止，不再量化、评测
        assert engine.run_id == 2
        assert len(harness.quantizer_kwargs) == 2
        assert harness.quant_run_calls == 1
        assert len(harness.bench_calls) == 1
        assert any("are identical to" in r.getMessage() for r in eq_log.records)

    def test_changed_quant_plan_keeps_the_loop_running(self, tmp_path, harness):
        harness.bench_results = [{"ceval": 69.0}, PASSING_RESULTS]
        harness.schema_plans = [{"plan": "a"}, {"plan": "b"}]
        engine = build_engine(tmp_path)
        stub_upgrades(engine, harness)

        engine.run()

        assert engine.run_id == 2
        assert harness.quant_run_calls == 2
        assert len(harness.bench_calls) == 2

    def test_missing_schema_stops_the_loop(self, tmp_path, harness, eq_log):
        harness.schema_plans = [None]
        engine = build_engine(tmp_path)

        engine.run()

        assert engine.run_id == 1
        assert harness.quantizer_kwargs == []
        assert harness.bench_calls == []
        assert any("AQT failed to generate schema" in r.getMessage() for r in eq_log.records)

    def test_quantization_failure_stops_before_serving(self, tmp_path, harness, eq_log):
        harness.quantization_fails = True
        engine = build_engine(tmp_path)

        engine.run()

        assert harness.server_starts == 0
        assert harness.bench_calls == []
        assert any("Quantization failed" in r.getMessage() for r in eq_log.records)

    def test_stale_quant_weights_are_removed_before_quantization(self, tmp_path, harness):
        harness.bench_results = [PASSING_RESULTS]
        engine = build_engine(tmp_path)
        stale = os.path.join(str(tmp_path), "current_run", "quantized_weights", "old_shard.bin")
        os.makedirs(os.path.dirname(stale), exist_ok=True)
        with open(stale, "wb") as f:
            f.write(b"old")

        engine.run()

        assert not os.path.exists(stale)

    def test_vllm_start_failure_stops_the_loop(self, tmp_path, harness, eq_log):
        harness.server_start_results = [False]
        engine = build_engine(tmp_path)

        engine.run()

        assert harness.bench_calls == []
        assert any("VLLM failed to start" in r.getMessage() for r in eq_log.records)
        assert archive_dirs(engine) == []

    def test_existing_sensitivity_scores_skip_the_analysis(self, tmp_path, harness):
        harness.bench_results = [PASSING_RESULTS]
        engine = build_engine(tmp_path)
        engine.aqt_tool.compute_sensitivity_scores_only = lambda flag=True: harness.compute_calls.append(flag)

        engine.run()

        assert harness.compute_calls == []

    def test_missing_sensitivity_scores_abort_before_the_first_trial(self, tmp_path, harness, eq_log):
        engine = EquiQuantEngine(make_config(tmp_path))   # 不写敏感度分数文件
        engine.aqt_tool.compute_sensitivity_scores_only = lambda flag=True: harness.compute_calls.append(flag)

        engine.run()

        assert harness.compute_calls == [True]
        assert engine.run_id == 0
        assert harness.aqt_commands == []
        assert any("Sensitivity scores missing" in r.getMessage() for r in eq_log.records)

    def test_mse_method_discards_previous_layer_configs(self, tmp_path, harness):
        harness.bench_results = [PASSING_RESULTS]
        engine = build_engine(tmp_path)
        os.makedirs(os.path.dirname(engine.aqt_tool.layer_configs_path), exist_ok=True)
        with open(engine.aqt_tool.layer_configs_path, "w", encoding="utf-8") as f:
            json.dump({"a": {"weight_bits": 16, "act_scope": "per_token"}}, f)

        engine.run()

        assert not os.path.exists(engine.aqt_tool.layer_configs_path)

    def test_aumann_shapley_method_keeps_mo_layer_configs(self, tmp_path, harness):
        harness.bench_results = [PASSING_RESULTS]
        engine = build_engine(tmp_path, aqt={"sensitivity_method": "aumann_shapley"})
        stub_re_solve(engine, harness)
        os.makedirs(os.path.dirname(engine.aqt_tool.layer_configs_path), exist_ok=True)
        with open(engine.aqt_tool.layer_configs_path, "w", encoding="utf-8") as f:
            f.write("{}")

        engine.run()

        assert os.path.exists(engine.aqt_tool.layer_configs_path)
        assert harness.re_solve_calls == 0       # 首轮达标，不重求解


class TestMoResolve:
    """aumann_shapley 方法：精度不达标时调大 effective_bits 重新求解，替代逐层回退。"""

    def _build(self, tmp_path, harness):
        engine = build_engine(tmp_path, aqt={"sensitivity_method": "aumann_shapley"})
        stub_upgrades(engine, harness)
        stub_re_solve(engine, harness)
        return engine

    def test_low_accuracy_triggers_re_solve_and_stops_vllm_first(self, tmp_path, harness):
        harness.bench_results = [{"ceval": 69.0}, PASSING_RESULTS]
        engine = self._build(tmp_path, harness)

        engine.run()

        assert engine.run_id == 2
        assert harness.re_solve_calls == 1
        assert harness.upgrade_ks == []            # MO 方法不走 apply_upgrades
        # 评测结束后停 vLLM 释放显存，重求解；finally 中再停一次
        assert harness.server_stops >= 2
        assert harness.server_starts == 2
        assert len(archive_dirs(engine)) == 1

    def test_re_solve_refused_stops_the_loop(self, tmp_path, harness, eq_log):
        harness.bench_results = [{"ceval": 69.0}]
        harness.re_solve_results = [False]
        engine = self._build(tmp_path, harness)

        engine.run()

        assert engine.run_id == 1
        assert harness.re_solve_calls == 1
        assert len(harness.bench_calls) == 1
        assert any("MO无法提供更宽松的配置" in r.getMessage() for r in eq_log.records)


class TestWarmupRetry:
    """方案B：warmup 失败（精度 0.0 且日志含服务端故障信号）时重启 vLLM 重跑一次。"""

    def test_warmup_failure_restarts_vllm_and_re_benchmarks(self, tmp_path, harness):
        harness.bench_results = [{"ceval": 0.0}, PASSING_RESULTS]
        harness.warmup_flags = [True, False]
        engine = build_engine(tmp_path)
        stub_upgrades(engine, harness)

        engine.run()

        assert engine.run_id == 1
        assert engine.last_results == PASSING_RESULTS
        assert harness.server_starts == 2
        assert harness.server_stops == 2          # 重启前停一次 + finally
        assert len(harness.bench_calls) == 2
        assert harness.upgrade_ks == []
        assert len(archive_dirs(engine)) == 1

    def test_zero_accuracy_without_warmup_signal_is_not_retried(self, tmp_path, harness):
        harness.bench_results = [{"ceval": 0.0}, {"ceval": 0.0}]
        harness.schema_plans = [{"plan": "a"}, {"plan": "b"}, None]  # 第 3 轮 AQT 失败，让循环停下
        engine = build_engine(tmp_path)
        stub_upgrades(engine, harness)

        engine.run()

        assert len(harness.bench_calls) == 2     # 两轮各评测一次，而不是同一轮重试
        assert harness.server_starts == 2
        assert harness.upgrade_ks == [15, 15]

    def test_warmup_retry_is_attempted_only_once(self, tmp_path, harness):
        harness.bench_results = [{"ceval": 0.0}, {"ceval": 0.0}, {"ceval": 0.0}]
        harness.warmup_flags = [True, True, True]
        harness.schema_plans = [{"plan": "a"}, {"plan": "b"}, None]   # 第 3 轮 AQT 失败，让循环停下
        engine = build_engine(tmp_path)
        stub_upgrades(engine, harness)

        engine.run()

        # 第 1 轮：评测 → 重试评测（仍失败，不再重试）→ 回退；第 2 轮同样；共 4 次评测
        assert len(harness.bench_calls) == 4
        assert engine.run_id == 3

    def test_failed_restart_keeps_the_current_results(self, tmp_path, harness, eq_log):
        harness.bench_results = [{"ceval": 0.0}]
        harness.warmup_flags = [True]
        harness.server_start_results = [True, False]
        harness.schema_plans = [{"plan": "a"}, None]
        engine = build_engine(tmp_path)
        stub_upgrades(engine, harness)

        engine.run()

        assert engine.last_results == {"ceval": 0.0}
        assert len(harness.bench_calls) == 1
        assert harness.server_starts == 2
        assert any("failed to restart after warmup failure" in r.getMessage() for r in eq_log.records)

    def test_retry_is_driven_only_by_the_bencher_flag(self, tmp_path, harness):
        # 引擎只看 bencher.last_warmup_failed，不再复查精度；"精度为 0.0 才置位"由 bencher 保证
        harness.bench_results = [PASSING_RESULTS, PASSING_RESULTS]
        harness.warmup_flags = [True, False]
        engine = build_engine(tmp_path)

        engine.run()

        assert engine.run_id == 1
        assert harness.server_starts == 2
        assert harness.server_stops == 2
        assert len(harness.bench_calls) == 2
        assert len(archive_dirs(engine)) == 1

    def test_npu_cache_is_flushed_when_npu_is_available(self, tmp_path, harness, monkeypatch):
        import torch_npu

        npu_calls = []
        monkeypatch.setattr(torch_npu.npu, "is_available", lambda: True)
        monkeypatch.setattr(torch_npu.npu, "synchronize", lambda: npu_calls.append("synchronize"))
        monkeypatch.setattr(torch_npu.npu, "empty_cache", lambda: npu_calls.append("empty_cache"))
        harness.bench_results = [{"ceval": 0.0}, PASSING_RESULTS]
        harness.warmup_flags = [True, False]
        engine = build_engine(tmp_path)

        engine.run()

        assert npu_calls == ["synchronize", "empty_cache", "empty_cache"]

    def test_npu_cache_is_untouched_without_npu(self, tmp_path, harness, monkeypatch):
        import torch_npu

        def forbidden():
            raise AssertionError("没有 NPU 时不应调用 torch.npu")

        monkeypatch.setattr(torch_npu.npu, "is_available", lambda: False)
        monkeypatch.setattr(torch_npu.npu, "synchronize", forbidden)
        monkeypatch.setattr(torch_npu.npu, "empty_cache", forbidden)
        harness.bench_results = [{"ceval": 0.0}, PASSING_RESULTS]
        harness.warmup_flags = [True, False]
        engine = build_engine(tmp_path)

        engine.run()

        assert engine.last_results == PASSING_RESULTS


def write_trial_result(tmp_path, trial, dataset="ceval"):
    """模拟某一轮已经评完某个数据集：写出 summary.json（与 AisBencher 的落盘位置一致）。"""
    result_dir = os.path.join(str(tmp_path), "current_run", "aisbench_results", f"trial{trial:03d}", dataset)
    os.makedirs(result_dir, exist_ok=True)
    with open(os.path.join(result_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"accuracy": 70.0}, f)


def make_run_dir(tmp_path, run):
    """模拟某一轮已经生成过量化方案（aqt_tool.run() 的输出目录）。"""
    os.makedirs(os.path.join(str(tmp_path), "aqt_results", f"run{run:03d}"), exist_ok=True)


class TestTrialNumbering:
    """2026-12-06：Trial 编号跨启动连续。中断后重新启动时，不再从第 1 轮重新编号。"""

    def test_scan_only_counts_trial_directories(self, tmp_path, harness):
        engine = build_engine(tmp_path)
        make_run_dir(tmp_path, 2)
        make_run_dir(tmp_path, 7)
        write_trial_result(tmp_path, 3)
        write_trial_result(tmp_path, 5)
        os.makedirs(os.path.join(str(tmp_path), "best_weights", "trial_004_20261206_093210"))
        # 同目录下与 Trial 无关的条目不应被计入
        os.makedirs(os.path.join(str(tmp_path), "aqt_results", "minmax"), exist_ok=True)
        with open(os.path.join(str(tmp_path), "aqt_results", "run001.log"), "w", encoding="utf-8") as f:
            f.write("")
        os.makedirs(os.path.join(str(tmp_path), "current_run", "aisbench_results", "trial_abc"), exist_ok=True)

        assert engine_module._scan_trial_numbers(
            os.path.join(str(tmp_path), "aqt_results"),
            os.path.join(str(tmp_path), "current_run", "aisbench_results"),
            os.path.join(str(tmp_path), "best_weights"),
        ) == [2, 3, 4, 5, 7]

    def test_fresh_workspace_starts_from_trial_1(self, tmp_path, harness, eq_log):
        harness.bench_results = [PASSING_RESULTS]
        engine = build_engine(tmp_path)
        stub_upgrades(engine, harness)

        engine.run()

        assert engine.run_id == 1
        assert any("starting from Trial 1" in r.getMessage() for r in eq_log.records)

    def test_interrupted_trial_keeps_its_number(self, tmp_path, harness, eq_log):
        # 上一次启动：第 1、2 轮已评测，第 3 轮只生成了量化方案就中断了（没有评测结果）
        harness.bench_results = [PASSING_RESULTS]
        engine = build_engine(tmp_path)
        stub_upgrades(engine, harness)
        for run in (1, 2, 3):
            make_run_dir(tmp_path, run)
        write_trial_result(tmp_path, 1)
        write_trial_result(tmp_path, 2)

        engine.run()

        assert engine.run_id == 3                     # 沿用被中断那一轮的编号
        assert harness.bencher_kwargs[0]["run_id"] == 3
        assert f"run{3:03d}" in harness.aqt_commands[0]
        [archive_name] = archive_dirs(engine)
        assert archive_name.startswith("trial_003_")
        with open(os.path.join(str(tmp_path), "best_weights", archive_name, "metrics.json"), encoding="utf-8") as f:
            assert json.load(f)["run_id"] == 3
        assert any("keeps the number Trial 3" in r.getMessage() for r in eq_log.records)

    def test_finished_trials_continue_with_the_next_number(self, tmp_path, harness, eq_log):
        # 上一次启动：第 1 轮已归档，第 2 轮评完但没有达标（按提前停止处理，只有第一个数据集的结果）
        harness.bench_results = [PASSING_RESULTS]
        engine = build_engine(tmp_path)
        stub_upgrades(engine, harness)
        make_run_dir(tmp_path, 1)
        make_run_dir(tmp_path, 2)
        os.makedirs(os.path.join(str(tmp_path), "best_weights", "trial_001_20261205_120000"))
        write_trial_result(tmp_path, 2)

        engine.run()

        assert engine.run_id == 3
        assert harness.bencher_kwargs[0]["run_id"] == 3
        assert any("continuing with Trial 3" in r.getMessage() for r in eq_log.records)

    def test_archived_latest_trial_counts_as_finished(self, tmp_path, harness):
        # current_run 和 aqt_results 被清空，只剩 best_weights 里的归档
        harness.bench_results = [PASSING_RESULTS]
        engine = build_engine(tmp_path)
        stub_upgrades(engine, harness)
        os.makedirs(os.path.join(str(tmp_path), "best_weights", "trial_004_20261206_093210"))

        engine.run()

        assert engine.run_id == 5
        assert len(archive_dirs(engine)) == 2           # 旧的 trial_004_* 不受影响

    def test_trial_interrupted_after_a_result_gets_the_next_number(self, tmp_path, harness):
        # 第 3 轮已经评出一个数据集后才中断：引擎无法区分"提前停止"和"中途中断"，按已完成处理
        harness.bench_results = [PASSING_RESULTS]
        engine = build_engine(tmp_path)
        stub_upgrades(engine, harness)
        for run in (1, 2, 3):
            make_run_dir(tmp_path, run)
        write_trial_result(tmp_path, 3)

        engine.run()

        assert engine.run_id == 4
