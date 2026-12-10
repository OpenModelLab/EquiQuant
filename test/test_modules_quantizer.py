# -*- coding: utf-8 -*-
"""src/modules/quantizer.py 的单元测试：msmodelslim / llmcompressor 量化配置的生成与量化命令拼装。"""
import json
import os

import pytest
import yaml

from src.modules import quantizer as quantizer_module
from src.modules.quantizer import (
    SUPPORTED_QUANTIZERS,
    SUPPORTED_QUANTIZATION_SCHEMAS,
    FlowStyleList,
    LLMCompressorQuantizer,
    ModelslimQuantizer,
)
from src.utils.shell import ShellRunner


def json_dump(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


SCHEMA = {
    "w4a8_dynamic": {
        "include": ["*model.layers.0.mlp.experts.gate_proj*", "*model.layers.0.self_attn.q_proj*"],
        "exclude": ["*model.layers.1.mlp.experts.down_proj*"],
    },
    "w8a8_dynamic": {"include": ["*model.layers.2.self_attn.o_proj*"], "exclude": ["*keep*", "*model.layers.0.self_attn.q_proj*"]},
    "w8a8_default": {"include": ["*model.layers.3.self_attn.o_proj*"], "exclude": []},
}

TEMPLATE = {
    "v1": {
        "qconfigs": {
            "default_w8a8_dynamic": {"act": {"scope": "per_token"}, "weight": {"scope": "per_channel", "dtype": "int8"}},
            "default_w4a8_dynamic_perchannel": {"act": {"scope": "per_token"}, "weight": {"scope": "per_channel", "dtype": "int4"}},
        },
        "process": [{
            "type": "group",
            "configs": [
                {"type": "linear_quant", "qconfig_ref": "default_w4a8_dynamic_perchannel", "include": ["stale"], "exclude": ["stale"]},
                {"type": "linear_quant", "qconfig_ref": "default_w8a8_dynamic"},
            ],
        }],
        "save": [{"type": "ascendv1_saver", "part_file_size": 4}],
        "metadata": {
            "config_id": "qwen3-w4a8-v1",
            "score": 90,
            "verified_model_types": ["qwen3_moe"],
            "label": {"is_sparse": True, "kv_cache": True},
        },
    }
}

QUANT_CONFIG = {
    "model_type": "Qwen3-30B-A3B",
    "w_bit": 4,
    "a_bit": 8,
    "device": "npu",
    "trust_remote_code": True,
    "visible_devices": "0",
    "template_config": TEMPLATE,
}


def make_modelslim(tmp_path, quant_config=None, schema=SCHEMA, template=None):
    import copy

    config = copy.deepcopy(QUANT_CONFIG)
    config.update(quant_config or {})
    if template is not None:
        config["template_config"] = template
    schema_path = str(tmp_path / "hybrid_quant_schema.json")
    if schema is not None:
        json_dump(schema_path, schema)
    output_config_path = str(tmp_path / "out" / "generated_modelslim_config.yaml")
    # 量化器只负责写文件，输出目录由调用方（engine 的 current_run_dir）创建
    os.makedirs(os.path.dirname(output_config_path), exist_ok=True)
    return ModelslimQuantizer(
        quant_config=config,
        base_model_path=str(tmp_path / "model"),
        fallback_layers=["lm_head"],
        output_config_path=output_config_path,
        output_weights_path=str(tmp_path / "out" / "weights"),
        hybrid_quant_schema_path=schema_path,
        hybrid_quant_schema_re_path=str(tmp_path / "hybrid_quant_schema_re.json"),
        quant_log_path=str(tmp_path / "out" / "msmodelslim.log"),
    )


def load_output(quantizer):
    with open(quantizer.output_config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def int4_configs(root):
    return [c for p in root["spec"]["process"] for c in p["configs"] if c["qconfig"]["weight"]["dtype"] == "int4"]


def int8_configs(root, act_scope):
    return [c for p in root["spec"]["process"] for c in p["configs"]
            if c["qconfig"]["weight"]["dtype"] == "int8" and c["qconfig"]["act"]["scope"] == act_scope]


@pytest.fixture
def run_cmd(monkeypatch):
    calls = []
    state = {"success": True, "stdout": "quantizing\n"}

    def fake_run_cmd(cmd, timeout=None, log_path=None, cwd=None):
        calls.append({"cmd": cmd, "timeout": timeout, "log_path": log_path, "cwd": cwd})
        return state["success"], state["stdout"], ""

    monkeypatch.setattr(ShellRunner, "run_cmd", staticmethod(fake_run_cmd))
    state["calls"] = calls
    return state


class TestModuleConstants:
    def test_supported_values(self):
        assert SUPPORTED_QUANTIZERS == ["msmodelslim", "llmcompressor"]
        assert set(SUPPORTED_QUANTIZATION_SCHEMAS) == {"float", "w8a8_dynamic", "w8a8_default", "w4a8_dynamic"}

    def test_flow_style_lists_are_dumped_inline(self, tmp_path):
        # FlowStyleList 注册在 PyYAML 的 dumper 上，用于让 include/exclude 以行内形式输出
        assert yaml.dump({"x": FlowStyleList(["a", "b"])}).strip() == "x: [a, b]"


class TestModelslimConfigGeneration:
    def test_template_sections_are_rendered(self, tmp_path):
        quantizer = make_modelslim(tmp_path)
        root = load_output(quantizer)

        assert root["apiversion"] == "modelslim_v1"
        assert root["metadata"]["config_id"] == "qwen3-w4a8-v1"
        assert root["metadata"]["score"] == 90
        assert root["metadata"]["verified_model_types"] == ["qwen3_moe"]
        assert root["metadata"]["label"] == {"w_bit": 4, "a_bit": 8, "is_sparse": True, "kv_cache": True}
        assert root["spec"]["save"] == [{"type": "ascendv1_saver", "part_file_size": 4}]
        assert root["default_w8a8_dynamic"]["act"] == {"scope": "per_token", "dtype": "int8", "symmetric": True, "method": "minmax"}
        assert root["default_w8a8_dynamic"]["weight"] == {"scope": "per_channel", "dtype": "int8", "symmetric": True, "method": "minmax"}
        assert root["default_w4a8_dynamic_perchannel"]["weight"]["dtype"] == "int4"
        # 用户在 process 里预填的 include/exclude 被 AQT 的 schema 覆盖
        stale = [c for p in root["spec"]["process"] for c in p["configs"] if c["include"] == ["stale"]]
        assert stale == []

    def test_qconfig_references_become_yaml_anchors(self, tmp_path):
        quantizer = make_modelslim(tmp_path)
        # 只看 ruamel 生成的中间结果：重新调用基础配置生成，不走 schema 填充
        quantizer._generate_base_v1_config()

        with open(quantizer.output_config_path, "r", encoding="utf-8") as f:
            text = f.read()

        assert "&default_w4a8_dynamic_perchannel" in text
        assert "&default_w8a8_dynamic" in text
        assert "*default_w4a8_dynamic_perchannel" in text
        assert "*default_w8a8_dynamic" in text

    def test_unknown_qconfig_ref_raises(self, tmp_path):
        template = {"v1": {"qconfigs": TEMPLATE["v1"]["qconfigs"], "process": [
            {"type": "group", "configs": [{"type": "linear_quant", "qconfig_ref": "no_such_qconfig"}]}
        ]}}

        with pytest.raises(ValueError, match="no_such_qconfig"):
            make_modelslim(tmp_path, template=template)

    def test_missing_schema_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            make_modelslim(tmp_path, schema=None)

    def test_default_qconfigs_when_template_has_no_v1_section(self, tmp_path):
        quantizer = make_modelslim(tmp_path, template={"v1_qconfigs": {}, "v1_process": [], "v1_save": []})
        root = load_output(quantizer)

        assert [c["qconfig"]["weight"]["dtype"] for p in root["spec"]["process"] for c in p["configs"]] == [
            "int4", "int4", "int8"
        ]
        assert root["default_w4a8_dynamic_pergroup"]["weight"]["ext"] == {"group_size": 64}
        assert root["spec"]["save"] == [{"type": "ascendv1_saver", "part_file_size": 4}]

    def test_metadata_defaults_from_quantization_config(self, tmp_path):
        quantizer = make_modelslim(tmp_path, template={"v1": {"qconfigs": TEMPLATE["v1"]["qconfigs"]}})
        root = load_output(quantizer)

        assert root["metadata"]["config_id"] == "qwen3-w4a8-v1"
        assert root["metadata"]["verified_model_types"] == ["Qwen3-30B-A3B"]
        assert root["metadata"]["label"] == {"w_bit": 4, "a_bit": 8, "is_sparse": False, "kv_cache": False}

    def test_multimodal_model_uses_vlm_apiversion_and_dataset(self, tmp_path):
        quantizer = make_modelslim(tmp_path, {"is_mm": True})
        root = load_output(quantizer)

        assert root["apiversion"] == "multimodal_vlm_modelslim_v1"
        assert root["spec"]["dataset"] == "calibImages"
        assert root["spec"]["default_text"] == "Describe the image in detail."

    def test_llm_uses_the_aqt_calibration_data(self, tmp_path):
        quantizer = make_modelslim(tmp_path, {"quant_data_path": "/data/calib.jsonl"})

        assert load_output(quantizer)["spec"]["dataset"] == "/data/calib.jsonl"

    def test_llm_without_calibration_data_warns(self, tmp_path, eq_log):
        quantizer = make_modelslim(tmp_path)

        assert "dataset" not in load_output(quantizer)["spec"]
        assert any("mix_calib.jsonl" in r.getMessage() for r in eq_log.records)


class TestSchemaFilling:
    def test_non_expert_w4a8_layers_are_demoted_to_w8a8_dynamic(self, tmp_path, eq_log):
        quantizer = make_modelslim(tmp_path)
        root = load_output(quantizer)

        # int4 配置只保留 experts
        [int4] = int4_configs(root)
        assert int4["include"] == ["*model.layers.0.mlp.experts.gate_proj*"]
        assert int4["exclude"] == ["*model.layers.1.mlp.experts.down_proj*"]
        # 降级的 q_proj 进入 w8a8_dynamic 的 include，并从其 exclude 中移除
        [int8_per_token] = int8_configs(root, "per_token")
        assert int8_per_token["include"] == ["*model.layers.2.self_attn.o_proj*", "*model.layers.0.self_attn.q_proj*"]
        assert int8_per_token["exclude"] == ["*keep*"]
        assert any("non-MoE Linear" in r.getMessage() for r in eq_log.records)

    def test_static_int8_config_gets_w8a8_default_schema(self, tmp_path):
        template = {"v1": {
            "qconfigs": {"static8": {"act": {"scope": "per_tensor"}, "weight": {"dtype": "int8"}}},
            "process": [{"type": "group", "configs": [{"type": "linear_quant", "qconfig_ref": "static8"}]}],
        }}
        schema = {"w8a8_default": {"include": ["*a*"], "exclude": ["*b*"]}}
        quantizer = make_modelslim(tmp_path, template=template, schema=schema)

        [static8] = int8_configs(load_output(quantizer), "per_tensor")

        assert (static8["include"], static8["exclude"]) == (["*a*"], ["*b*"])

    def test_mxfp8_and_mxfp4_schemas(self, tmp_path):
        template = {"v1": {
            "qconfigs": {
                "mx8": {"weight": {"dtype": "mxfp8"}},
                # mxfp4 权重按激活 dtype 分流：显式 act mxfp4 → w4a4_mxfp4；
                # 无 act 声明 → 默认 W4A8 MX 中间档 (w4a8_mxfp4)
                "mx4": {"weight": {"dtype": "mxfp4"}, "act": {"dtype": "mxfp4"}},
                "mx4w4a8": {"weight": {"dtype": "mxfp4"}, "act": {"dtype": "mxfp8"}},
            },
            "process": [{"type": "group", "configs": [
                {"type": "linear_quant", "qconfig_ref": "mx8"},
                {"type": "linear_quant", "qconfig_ref": "mx4"},
                {"type": "linear_quant", "qconfig_ref": "mx4w4a8"},
            ]}],
        }}
        schema = {
            "w8a8_mxfp8": {"include": ["*mx8*"], "exclude": []},
            "w4a4_mxfp4": {"include": ["*mx4*"], "exclude": []},
            "w4a8_mxfp4": {"include": ["*mx4w4a8*"], "exclude": []},
        }
        quantizer = make_modelslim(tmp_path, template=template, schema=schema)
        configs = [c for p in load_output(quantizer)["spec"]["process"] for c in p["configs"]]

        assert [c["include"] for c in configs] == [["*mx8*"], ["*mx4*"], ["*mx4w4a8*"]]

    def test_all_expert_w4a8_layers_are_kept(self, tmp_path, eq_log):
        schema = {"w4a8_dynamic": {"include": ["*model.layers.0.mlp.experts.up_proj*"], "exclude": []}}
        quantizer = make_modelslim(tmp_path, schema=schema)

        [int4] = int4_configs(load_output(quantizer))

        assert int4["include"] == ["*model.layers.0.mlp.experts.up_proj*"]
        assert not any("non-MoE Linear" in r.getMessage() for r in eq_log.records)

    def test_schema_section_missing_in_schema_file_yields_empty_lists(self, tmp_path):
        quantizer = make_modelslim(tmp_path, schema={})

        for process in load_output(quantizer)["spec"]["process"]:
            for config in process["configs"]:
                assert config["include"] == [] and config["exclude"] == []


class TestModelslimRun:
    def test_successful_quantization_returns_the_weights_path(self, tmp_path, run_cmd):
        quantizer = make_modelslim(tmp_path)

        assert quantizer.run() == quantizer.output_weights_path

    def test_quantization_command(self, tmp_path, run_cmd):
        quantizer = make_modelslim(tmp_path, {"visible_devices": "6"})
        quantizer.run()

        [call] = run_cmd["calls"]
        assert call["cmd"] == (
            "export ASCEND_RT_VISIBLE_DEVICES=6; "
            "msmodelslim quant "
            f"--model_path {quantizer.base_model_path} "
            f"--save_path {quantizer.output_weights_path} "
            f"--config_path {quantizer.output_config_path} "
            "--device npu "
            f"--model_type Qwen3-30B-A3B "
            "--trust_remote_code True"
        )
        assert call["timeout"] == 36000
        assert call["log_path"] == quantizer.quant_log_path

    def test_multi_card_quantization_passes_logical_device_ids(self, tmp_path, run_cmd):
        quantizer = make_modelslim(tmp_path, {"visible_devices": "6,7"})
        quantizer.run()

        assert "--device_id 0 1 " in run_cmd["calls"][0]["cmd"]
        assert "export ASCEND_RT_VISIBLE_DEVICES=6,7; " in run_cmd["calls"][0]["cmd"]

    def test_single_card_quantization_omits_device_id(self, tmp_path, run_cmd):
        quantizer = make_modelslim(tmp_path, {"visible_devices": "6"})
        quantizer.run()

        assert "--device_id" not in run_cmd["calls"][0]["cmd"]

    def test_failed_quantization_returns_none_and_logs_stdout_tail(self, tmp_path, run_cmd, eq_log):
        run_cmd["success"] = False
        run_cmd["stdout"] = "".join(f"line {i}\n" for i in range(100)) + "RuntimeError: oom\n"
        quantizer = make_modelslim(tmp_path)

        assert quantizer.run() is None
        assert any("Modelslim quantization failed" in r.getMessage() for r in eq_log.records)
        assert any("RuntimeError: oom" in r.getMessage() for r in eq_log.records)
        assert any("An error occurred during quantization run" in r.getMessage() for r in eq_log.records)

    def test_generated_config_is_valid_yaml(self, tmp_path):
        quantizer = make_modelslim(tmp_path)

        assert isinstance(load_output(quantizer), dict)


class TestLLMCompressorConfigGeneration:
    def _make(self, tmp_path, quant_config=None, schema_re=None):
        import copy

        config = {
            "modifier": "PTQ", "calib_data_path": "/data/calib.jsonl", "num_calibration_samples": 16,
            "max_sequence_length": 1024, "device": "npu", "visible_devices": "0",
            **copy.deepcopy(quant_config or {}),
        }
        schema_re_path = str(tmp_path / "hybrid_quant_schema_re.json")
        if schema_re is not None:
            json_dump(schema_re_path, schema_re)
        return LLMCompressorQuantizer(
            quant_config=config,
            base_model_path=str(tmp_path / "model"),
            fallback_layers=[],
            output_config_path=str(tmp_path / "out" / "generated_llmcompressor_config.py"),
            output_weights_path=str(tmp_path / "out" / "weights"),
            hybrid_quant_schema_path=str(tmp_path / "unused.json"),
            hybrid_quant_schema_re_path=schema_re_path,
            quant_log_path=str(tmp_path / "out" / "llmcompressor.log"),
        ), schema_re_path

    SCHEMA_RE = {
        "w8a8_dynamic": ["re:.*q_proj"],
        "w8a8_default": [],
        "w4a8_dynamic": ["model.layers.0.mlp.down_proj", "model.layers.1.mlp.down_proj"],
    }

    def _read(self, quantizer):
        with open(quantizer.output_config_path, "r", encoding="utf-8") as f:
            return f.read()

    def test_script_content(self, tmp_path):
        quantizer, _ = self._make(tmp_path, schema_re=self.SCHEMA_RE)
        script = self._read(quantizer)

        assert f"MODEL_ID = {str(tmp_path / 'model')!r}" in script
        assert f"SAVE_DIR = {quantizer.output_weights_path!r}" in script
        assert "device_map='npu'," in script
        assert "DATASET_ID = '/data/calib.jsonl'" in script
        assert "NUM_CALIBRATION_SAMPLES = 16" in script
        assert "MAX_SEQUENCE_LENGTH = 1024" in script
        assert "QuantizationModifier:" in script
        assert "targets: [\n" + " " * 22 + '"re:.*q_proj"' in script
        assert "targets: []" in script
        assert "targets: [\n" + " " * 22 + '"model.layers.0.mlp.down_proj"' in script
        # 三个量化分组：w8a8 动态、w8a8 静态、w4a8 动态
        assert script.count("group_") == 3
        assert "num_bits: 8" in script and "num_bits: 4" in script
        assert "oneshot(" in script and "save_compressed=True," in script
        # 生成的是可执行的 Python 脚本
        compile(script, quantizer.output_config_path, "exec")

    def test_modifier_mapping(self, tmp_path):
        for modifier, expected in (("AWQ", "AWQModifier"), ("GPTQ", "GPTQModifier"), ("PTQ", "QuantizationModifier")):
            quantizer, _ = self._make(tmp_path, {"modifier": modifier}, self.SCHEMA_RE)

            assert f"{expected}:" in self._read(quantizer)

    def test_unknown_modifier_falls_back_to_quantization_modifier(self, tmp_path):
        quantizer, _ = self._make(tmp_path, {"modifier": "HQQ"}, self.SCHEMA_RE)

        assert "QuantizationModifier:" in self._read(quantizer)

    def test_smoothing_is_only_added_when_enabled(self, tmp_path):
        quantizer, _ = self._make(tmp_path, {"enable_smoothquant": True, "smoothing_strength": 0.5}, self.SCHEMA_RE)
        smooth_script = self._read(quantizer)
        quantizer, _ = self._make(tmp_path, schema_re=self.SCHEMA_RE)

        assert "recipe.append(SmoothQuantModifier(smoothing_strength=0.5))" in smooth_script
        assert "SmoothQuantModifier(smoothing_strength" not in self._read(quantizer)

    def test_missing_schema_re_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            self._make(tmp_path, schema_re=None)


class TestLLMCompressorRun:
    def test_run_executes_the_generated_script(self, tmp_path, run_cmd):
        quantizer, _ = TestLLMCompressorConfigGeneration()._make(tmp_path, schema_re=TestLLMCompressorConfigGeneration.SCHEMA_RE)

        assert quantizer.run() == quantizer.output_weights_path
        [call] = run_cmd["calls"]
        assert call["cmd"] == f"export ASCEND_RT_VISIBLE_DEVICES=0; python {quantizer.output_config_path} "
        assert call["timeout"] == 10800
        assert call["log_path"] == quantizer.quant_log_path

    def test_failed_run_returns_none(self, tmp_path, run_cmd, eq_log):
        run_cmd["success"] = False
        quantizer, _ = TestLLMCompressorConfigGeneration()._make(
            tmp_path, schema_re=TestLLMCompressorConfigGeneration.SCHEMA_RE
        )

        assert quantizer.run() is None
        assert any("LLMCompressor quantization failed" in r.getMessage() for r in eq_log.records)


def test_base_quantizer_is_abstract():
    with pytest.raises(TypeError):
        quantizer_module.BaseQuantizer(
            quant_config={}, base_model_path="m", fallback_layers=[], output_config_path="c",
            output_weights_path="w", hybrid_quant_schema_path="s", hybrid_quant_schema_re_path="r",
            quant_log_path="l",
        )
