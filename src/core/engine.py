import os
import re
import json
import shutil
from datetime import datetime

from .strategy import TuningStrategy
from ..modules.aqt import AutomaticQuantizationTool
from ..modules.quantizer import ModelslimQuantizer, LLMCompressorQuantizer
from ..modules.server import VllmServer
from ..modules.bencher import AisBencher
from ..utils.logger import logger
from ..utils.logger import logger


QUANTIZER_MAPPING = {
    "msmodelslim": ModelslimQuantizer,
    "llmcompressor": LLMCompressorQuantizer,
}

QUANT_CONFIG_NAME = {
    "msmodelslim": "generated_modelslim_config.yaml",
    "llmcompressor": "generated_llmcompressor_config.py",
}

# Model Optimizer 不作为量化器使用（仅用于敏感度分析）
# 当 quantization_tool == "modeloptimizer" 时，实际量化仍由 msmodelslim 或 llmcompressor 完成
# 用户应设置 quantization_tool 为 msmodelslim/llmcompressor，
# 并通过 aqt_sensitivity_method: "aumann_shapley" 启用 MO 敏感度分析

# Trial 编号在工作区里的三种落盘形式
_RUN_DIR_RE = re.compile(r"^run(\d{3})$")
_TRIAL_DIR_RE = re.compile(r"^trial(\d{3})$")
_BEST_DIR_RE = re.compile(r"^trial_(\d{3})_")


def _scan_trial_numbers(aqt_results_root, aisbench_results_dir, best_weights_dir):
    """返回工作区里出现过的全部 Trial 编号（升序）。只看目录名，不读文件内容。"""
    found = set()
    for path, pattern in (
        (aqt_results_root, _RUN_DIR_RE),
        (aisbench_results_dir, _TRIAL_DIR_RE),
        (best_weights_dir, _BEST_DIR_RE),
    ):
        if not os.path.isdir(path):
            continue
        for name in os.listdir(path):
            m = pattern.match(name)
            if m and os.path.isdir(os.path.join(path, name)):
                found.add(int(m.group(1)))
    return sorted(found)


def _trial_has_result(trial, aisbench_results_dir, best_weights_dir, datasets):
    """某一轮是否已经有评测结果：归档到了 best_weights，或者任一数据集的 summary.json 已写出。"""
    prefix = f"trial_{trial:03d}_"
    if os.path.isdir(best_weights_dir) and any(
        n.startswith(prefix) for n in os.listdir(best_weights_dir)
    ):
        return True
    result_dir = os.path.join(aisbench_results_dir, f"trial{trial:03d}")
    return any(
        os.path.exists(os.path.join(result_dir, dataset, "summary.json"))
        for dataset in datasets
    )


class EquiQuantEngine:
    def __init__(self, config):
        self.config = config
        self.workspace = config["workspace"]
        self.evaluation_config = config["evaluation"]
        self.strategy = TuningStrategy(
            initial_fallback=config["strategy"]["initial_fallback_layers"]
        )
        default_tolerance = self.evaluation_config.get("tolerance_ratio", 1.00)
        self.target_accuracies = {}
        for name, data in self.evaluation_config.get("datasets", {}).items():
            tolerance = data.get("tolerance_ratio", default_tolerance)
            self.target_accuracies[name] = {
                "target_accuracy": data["target_accuracy"],
                "tolerance_ratio": tolerance,
            }
        self.last_results = None
        self.run_id = 0
        self.quantized_model_path = ""

        self.quantization_tool = config.get("quantization_tool", "msmodelslim")

        # 如果用户设置 quantization_tool 为 "modeloptimizer"，自动切换为 msmodelslim
        # 并强制使用 aumann_shapley 敏感度分析方法
        if self.quantization_tool == "modeloptimizer":
            logger.warning(
                "quantization_tool='modeloptimizer' is deprecated as a quantizer. "
                "Switching to 'msmodelslim' for actual quantization. "
                "Model Optimizer will be used for sensitivity analysis only."
            )
            self.quantization_tool = "msmodelslim"
            if "aqt" in config:
                config["aqt"]["sensitivity_method"] = "aumann_shapley"

        # AQT 相关
        self.aqt_config = config.get("aqt") or {}
        self.aqt_tool = None
        self.current_budget = None
        self._init_aqt()

    def run(self):
        logger.info("Starting EquiQuant optimization loop...")
        self._run_with_aqt()

    def _persist_successful_run(self, quantized_model_path, quant_config_path):
        best_base_dir = os.path.join(
            self.workspace["base_dir"], self.workspace["best_weights_dir"]
        )
        os.makedirs(best_base_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_dir = os.path.join(
            best_base_dir, f"trial_{self.run_id:03d}_{timestamp}"
        )
        os.makedirs(archive_dir, exist_ok=True)

        try:
            if os.path.isdir(quantized_model_path):
                dest = os.path.join(archive_dir, os.path.basename(quantized_model_path))
                if os.path.exists(dest):
                    shutil.rmtree(dest)
                shutil.copytree(quantized_model_path, dest)
            elif os.path.isfile(quantized_model_path):
                shutil.copy2(
                    quantized_model_path,
                    os.path.join(archive_dir, os.path.basename(quantized_model_path)),
                )
            else:
                logger.warning(
                    f"Quantized weights path does not exist: {quantized_model_path}"
                )
        except Exception as exc:
            logger.error(f"Failed to archive quantized weights: {exc}")

        if os.path.exists(quant_config_path):
            try:
                shutil.copy2(
                    quant_config_path,
                    os.path.join(archive_dir, os.path.basename(quant_config_path)),
                )
            except Exception as exc:
                logger.warning(f"Failed to copy quant config: {exc}")

        metadata = {
            "run_id": self.run_id,
            "fallback_layers": list(self.strategy.current_fallback),
            "results": self.last_results,
            "targets": self.target_accuracies,
            "timestamp": datetime.now().isoformat(),
        }

        metadata_path = os.path.join(archive_dir, "metrics.json")
        try:
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
        except Exception as exc:
            logger.warning(f"Failed to write metadata file {metadata_path}: {exc}")

        logger.info(f"Saved successful artifacts to {archive_dir}")

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _resolve_start_trial(self):
        """2026-12-06：Trial 编号跨启动连续。

        以前每次启动都从第 1 轮重新编号。寻优中断后重新启动时，新一轮的日志、评测结果会覆盖上一次
        启动的同名文件（aisbench_logs/*_trialNNN.log、aisbench_results/trialNNN），看日志时也分不清
        实际做过几轮。现在启动时扫描工作区里已有的 Trial 编号，返回"上一轮的编号"，循环里照常加 1：
          - 工作区里没有记录：返回 0，从第 1 轮开始；
          - 编号最大的那一轮已经有评测结果或已归档：返回它，从下一轮开始；
          - 编号最大的那一轮只有量化方案、没有任何评测结果：说明它被中断了，返回"它减 1"，
            本次启动的第 1 轮沿用这个编号。前提是重新启动后第 1 轮用的是同一份配置
            （现成的 aqt_results/layer_configs.json）。
        """
        aisbench_results_dir = os.path.join(
            self.workspace["base_dir"], self.workspace["current_run_dir"], "aisbench_results"
        )
        best_weights_dir = os.path.join(
            self.workspace["base_dir"], self.workspace["best_weights_dir"]
        )
        trials = _scan_trial_numbers(
            self.aqt_tool.results_root, aisbench_results_dir, best_weights_dir
        )
        last = trials[-1] if trials else 0
        if last == 0:
            logger.info("Trial numbering: no previous trial in the workspace, starting from Trial 1.")
            return 0
        datasets = list(self.evaluation_config.get("datasets", {}).keys())
        if _trial_has_result(last, aisbench_results_dir, best_weights_dir, datasets):
            logger.info(
                f"Trial numbering: {len(trials)} previous trial(s) found in the workspace "
                f"(latest: Trial {last}, already evaluated); continuing with Trial {last + 1}."
            )
            return last
        logger.info(
            f"Trial numbering: latest Trial {last} in the workspace has no evaluation result "
            f"(interrupted); the first trial of this launch keeps the number Trial {last}."
        )
        return last - 1

    def _init_aqt(self):
        self.aqt_tool = AutomaticQuantizationTool(
            aqt_config=self.aqt_config,
            tuning_strategy=self.config.get("tuning_strategy"),
            base_model_path=self.config["base_model_path"],
            workspace=self.workspace,
        )
        # 将 disabled_layers 传递给 AQT（供 Model Optimizer 方法使用）
        self.aqt_tool.config["disabled_layers"] = self.config.get("disable_names", [])

    # ------------------------------------------------------------------ #
    # Convergence check
    # ------------------------------------------------------------------ #
    def _read_quant_plan(self, hybrid_quant_schema_re_path, quant_config_path):
        """
        本轮量化输入的原始字节：(hybrid_quant_schema_re.json, 本轮生成的量化配置文件)。
        量化器的其余输入（quantization 配置、模型路径、回退层）在一次运行内不变，所以两轮的返回值
        相同 => 量化得到的是同一份权重，再评测一遍不会产生新的信息，没有必要再量化、再评测。

        2026-12-01 新增，取代原来的量化缓存（quant_cache）。夜间 20 轮实测：缓存只在"重启后的第 1 轮"
        和"MO 重求解后配置没有变化"的第 19、20 轮命中；后一种情况命中后仍是把第 18 轮的权重又评了
        两遍（三次结果完全相同），现在改为检测到这种情况直接停止迭代。
        """
        parts = []
        for path in (hybrid_quant_schema_re_path, quant_config_path):
            parts.append(open(path, "rb").read() if path and os.path.exists(path) else b"")
        return tuple(parts)

    def _assess_results(self, results):
        """
        返回每个数据集的状态：low / ok / high / missing
        """
        status = {}
        for name, target_cfg in self.target_accuracies.items():
            value = results.get(name) if results else None
            if value is None:
                status[name] = "missing"
                continue
            lower, upper = self._calculate_bounds(target_cfg)
            if value < lower:
                status[name] = "low"
            elif value > upper:
                status[name] = "high"
            else:
                status[name] = "ok"
            logger.info(f"Dataset {name}: value={value:.4f}, bounds=[{lower:.4f}, {upper:.4f}], status={status[name]}")
        return status

    def _calculate_bounds(self, target_cfg):
        if isinstance(target_cfg, dict):
            target = target_cfg.get("target_accuracy") or target_cfg.get("target")
            tolerance = target_cfg.get("tolerance_ratio") or target_cfg.get(
                "tolerance", 0.01
            )
        else:
            target = target_cfg
            tolerance = 0.01

        if target is None:
            raise ValueError("Target accuracy must be provided for each dataset.")

        # Relative tolerance: 0.01 means 1% of target
        delta = target * tolerance
        lower = target - delta
        upper = target + delta
        return lower, upper

    # ------------------------------------------------------------------ #
    # Workflows
    # ------------------------------------------------------------------ #
    def _run_with_aqt(self):
        # Step 0: Sensitivity Analysis
        logger.info(f"\n{'=' * 20} Sensitivity Analysis (AQT) {'=' * 20}")
        if os.path.exists(self.aqt_tool.sensitivity_scores_save_path):
            logger.info("Sensitivity scores already exist, skipping analysis.")
        else:
            logger.info("Computing sensitivity scores.")
            self.aqt_tool.compute_sensitivity_scores_only()
            if not os.path.exists(self.aqt_tool.sensitivity_scores_save_path):
                logger.error("Sensitivity scores missing. Analysis failed.")
                return

        # Adaptive Search Tuning Parameters
        base_layer_step = int(self.aqt_config.get("base_layer_step", 5))
        min_step = int(self.aqt_config.get("min_layer_step", 1))
        max_step = int(self.aqt_config.get("max_layer_step", 15))
        gap_threshold = float(self.aqt_config.get("gap_threshold", 0.05)) # Gap > 5% is "large"

        # Reset stateful config
        # 注意：当使用 aumann_shapley 方法时，MO 已生成最优 layer_configs，
        # 保留它让首 trial 直接使用 MO 的最优配置；后续 trial 仍走自适应回退
        sensitivity_method = self.aqt_config.get("sensitivity_method", "mse")
        if sensitivity_method == "aumann_shapley":
            # MO 方法：保留 MO 生成的 layer_configs（如果存在）
            if os.path.exists(self.aqt_tool.layer_configs_path):
                logger.info(
                    "Using Model Optimizer generated layer_configs for first trial "
                    "(optimal config from ILP/LP solver)."
                )
            else:
                logger.info("MO layer_configs not found, will use launch.py heuristic.")
        else:
            # MSE 方法：重置 layer_configs（原逻辑）
            if os.path.exists(self.aqt_tool.layer_configs_path):
                os.remove(self.aqt_tool.layer_configs_path)

        # 上一轮的量化输入，用于收敛检测（见 _read_quant_plan）
        prev_quant_plan = None
        # 2026-12-06: Trial 编号跨启动连续（见 _resolve_start_trial）
        self.run_id = self._resolve_start_trial()
        while True:
            self.run_id += 1
            logger.info(f"\n{'=' * 20} Trial {self.run_id} (Adaptive Search) {'=' * 20}")
            current_run_dir = os.path.join(
                self.workspace["base_dir"], self.workspace["current_run_dir"]
            )
            os.makedirs(current_run_dir, exist_ok=True)
            quant_config_path = os.path.join(
                current_run_dir, QUANT_CONFIG_NAME[self.quantization_tool]
            )
            quant_weights_path = os.path.join(
                current_run_dir, self.workspace["quant_weights_dir"]
            )

            try:
                # Step 1: AQT Logic (Stateful)
                hybrid_quant_schema_path, hybrid_quant_schema_re_path = (
                    self.aqt_tool.run(run_id=self.run_id)
                )
                if not os.path.exists(hybrid_quant_schema_path):
                    logger.error("AQT failed to generate schema. Stopping.")
                    break

                # Step 2: Quantization
                quant_log_path = os.path.join(current_run_dir, f"{self.quantization_tool}.log")
                quantizer_cls = QUANTIZER_MAPPING[self.quantization_tool]
                quantizer = quantizer_cls(
                    quant_config=self.config["quantization"],
                    base_model_path=self.config["base_model_path"],
                    fallback_layers=self.config.get("disable_names"),
                    output_config_path=quant_config_path,
                    output_weights_path=quant_weights_path,
                    hybrid_quant_schema_path=hybrid_quant_schema_path,
                    hybrid_quant_schema_re_path=hybrid_quant_schema_re_path,
                    quant_log_path=quant_log_path,
                )

                # 收敛检测（2026-12-01）：量化器构造时已经写出本轮的量化配置文件，所以这里读到的是本轮的输入。
                # 与上一轮完全相同 => MO 重求解没有改变配置，再量化得到的是同一份权重，评测只是重复一遍，
                # 直接停止迭代（夜间实测：15.0 bit 之后 MO 的解不再变化，第 19、20 轮就是重复评测）。
                quant_plan = self._read_quant_plan(hybrid_quant_schema_re_path, quant_config_path)
                if quant_plan == prev_quant_plan:
                    logger.info(
                        f"Quantization inputs (schema_re + generated config) are identical to "
                        f"Trial {self.run_id - 1}: the re-solve did not change the config. Stopping."
                    )
                    break
                prev_quant_plan = quant_plan

                # 2026-11-27: 量化前先清掉上一轮留下的产物。msmodelslim 只往 save_path 里写、不删
                # 旧文件；分片数变化时（实测 8 片 -> 9 片）新旧分片会在同一目录并存，vLLM 按通配符
                # 把目录下全部 *.safetensors 都加载进来（实测 0/17 片、58.41 GiB），随后在权重加载
                # 阶段报 'AscendMergedColumnParallelLinear' object has no attribute 'data'。
                if os.path.exists(quant_weights_path):
                    shutil.rmtree(quant_weights_path)
                quantized_model_path = quantizer.run()
                if not quantized_model_path or not os.path.exists(quantized_model_path):
                    logger.error("Quantization failed. Stopping.")
                    break

                # Wait for NPU HBM to fully release after quantization process exits.
                # vLLM-Ascend _init_device() checks free memory at startup; if the
                # quantization process (msmodelslim on different NPU cards) just exited,
                # the driver/HBM回收 has a delay, causing transient free-memory shortage
                # (e.g. 31.57GB free vs 48.77GB needed at 0.8 util). 30s sleep ensures
                # full HBM回收 before vLLM probes free memory.
                import time as _time_quant
                logger.info("Quantization done. Waiting 30s for NPU HBM release before vLLM startup...")
                _time_quant.sleep(30)

                # Step 3: Serving
                vllm_log_path = os.path.join(current_run_dir, "vllm_server.log")
                server = VllmServer(
                    model_path=quantized_model_path,
                    server_config=self.config["vllm_server"],
                    log_file_path=vllm_log_path,
                    cwd=self.workspace["base_dir"],
                )

                if not server.start():
                    logger.error("VLLM failed to start. Stopping.")
                    break

                # Step 4: Benchmarking with Early Stopping
                # 方案B：warmup 失败自动重试（最多 1 次）。
                # Trial 2 出现 NPU graph replay hang（31 分钟后超时崩溃），根因怀疑
                # 是 MO 敏感度分析后 NPU 共享内存/HCCL 状态残留。方案C（mo_sensitivity.py
                # 清理增强）治本，此处兜底：检测到 warmup 失败信号后重启 vLLM 重跑评测，
                # 避免一次偶发 hang 直接判 0.0% 浪费整个 trial。
                def check_accuracy(alias, acc):
                    target_cfg = self.target_accuracies.get(alias)
                    lower, _ = self._calculate_bounds(target_cfg)
                    return acc >= lower

                max_bench_retries = 1
                bench_attempt = 0
                while True:
                    bencher = AisBencher(
                        eval_config=self.evaluation_config,
                        server_config=self.config["vllm_server"],
                        quantized_model_path=quantized_model_path,
                        current_run_dir=current_run_dir,
                        run_id=self.run_id,
                        child_cwd=self.workspace["base_dir"],
                    )
                    self.last_results = bencher.run(early_stop_fn=check_accuracy)
                    logger.info(
                        f"Trial {self.run_id} Results (Partial/Full): {self.last_results}"
                    )

                    # 方案B：warmup 失败检测 + 重试
                    if (
                        bencher.last_warmup_failed
                        and bench_attempt < max_bench_retries
                    ):
                        bench_attempt += 1
                        logger.warning(
                            f"Warmup failure detected (attempt {bench_attempt}/"
                            f"{max_bench_retries}). Restarting vLLM and re-benchmarking..."
                        )
                        # 停止当前 vLLM，彻底清理 NPU 状态后重启
                        server.stop()
                        import time as _time_warmup
                        import gc as _gc_warmup
                        import torch as _torch_warmup
                        _time_warmup.sleep(10)
                        _gc_warmup.collect()
                        if _torch_warmup.npu.is_available():
                            _torch_warmup.npu.synchronize()
                            _torch_warmup.npu.empty_cache()
                            _gc_warmup.collect()
                            _torch_warmup.npu.empty_cache()
                        # 清理 vLLM 可能残留的共享内存段
                        try:
                            import glob as _glob_warmup
                            for _shm in _glob_warmup.glob("/dev/shm/vllm*"):
                                try:
                                    os.remove(_shm)
                                except OSError:
                                    pass
                        except Exception:
                            pass
                        _time_warmup.sleep(20)
                        logger.info("NPU cleaned. Restarting vLLM for re-benchmark...")
                        # 重启 vLLM
                        if not server.start():
                            logger.error(
                                "VLLM failed to restart after warmup failure. "
                                "Keeping current results."
                            )
                            break
                        continue
                    break

                # Step 5: Adaptive Assessment
                status = self._assess_results(self.last_results)
                # is_passed is True if all datasets meet or exceed the accuracy floor (ok/high)
                is_passed = all(v in ("ok", "high") for v in status.values())

                if is_passed:
                    self._persist_successful_run(quantized_model_path, quant_config_path)
                    logger.info("Target accuracy satisfied (all datasets ok or high). Optimization complete.")
                    break

                # Calculate Gap and Adaptive Step Size K
                # Note: Gap is only calculated for evaluated datasets; missing ones are ignored.
                max_gap = 0.0
                evaluated_gaps = []
                for name, target_cfg in self.target_accuracies.items():
                    if name in self.last_results:
                        target = target_cfg.get("target_accuracy", 0.0)
                        current = self.last_results[name]
                        gap = target - current
                        evaluated_gaps.append(gap)
                
                if evaluated_gaps:
                    max_gap = max(evaluated_gaps)
                else:
                    # Fallback if somehow no results were returned
                    max_gap = gap_threshold 
                
                # Adaptive K logic
                k = int(base_layer_step * (max_gap / gap_threshold))
                k = max(min_step, min(k, max_step))
                
                logger.info(f"Accuracy shortfall: {max_gap:.4f}. Adaptive step size K = {k} layers.")
                
                # Apply Upgrades to State
                # 方案B：aumann_shapley 方法下，精度不达标时调大 effective_bits
                # 重新调用 MO 求解（复用缓存的敏感度分数），替代 EQ 的逐层贪心回退。
                # MSE 方法保持原有的 apply_upgrades 逐层回退逻辑。
                if sensitivity_method == "aumann_shapley":
                    # MO 敏感度分析需要加载完整模型到相同 NPU 卡，必须先停 vllm 释放显存，否则 OOM
                    if "server" in locals() and server.process.process:
                        server.stop()
                        import time as _time
                        _time.sleep(5)  # 等待 NPU 显存回收
                    re_solved = self.aqt_tool.resolve_with_higher_budget()
                    # MO 分析在主进程内加载 60GB 模型到 NPU 6,7；即使 mo_sensitivity.py
                    # 末尾 del model + empty_cache，MO 内部 observer/checkpoint 可能仍持有
                    # tensor 引用致 HBM 不释放（实测 NPU 7 残留 ~30GB）。下一 trial 的
                    # vLLM 在 NPU 6,7 启动需 48.77GB @ 0.8 util，残留显存会致启动失败。
                    # 显式二次清理 + 30s 等待，确保 HBM 真正回收。
                    import gc as _gc_re
                    import torch as _torch_re
                    _gc_re.collect()
                    if _torch_re.npu.is_available():
                        _torch_re.npu.synchronize()
                        _torch_re.npu.empty_cache()
                        _gc_re.collect()
                        _torch_re.npu.empty_cache()
                    # 方案C：清理 /dev/shm 共享内存段（同 mo_sensitivity.py 末尾逻辑）
                    try:
                        import glob as _glob_re
                        for _shm_re in _glob_re.glob("/dev/shm/vllm*") + _glob_re.glob("/dev/shm/nccl-*") + _glob_re.glob("/dev/shm/torch_*"):
                            try:
                                os.remove(_shm_re)
                            except OSError:
                                pass
                    except Exception:
                        pass
                    _time.sleep(30)
                    logger.info("MO re-solve done. NPU cleaned + 30s waited for HBM release.")
                    if not re_solved:
                        logger.info(
                            "effective_bits已达上限，MO无法提供更宽松的配置。"
                            "停止迭代。"
                        )
                        break
                else:
                    self.aqt_tool.apply_upgrades(k)
                # Note: Next iteration will use the updated layer_configs_path in self.aqt_tool.run()

            finally:
                if "server" in locals() and server.process.process:
                    server.stop()
