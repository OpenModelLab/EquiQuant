# -*- coding: utf-8 -*-
"""src/aqt/mo_sensitivity.py 的单元测试：Model Optimizer 结果到 EquiQuant 格式的纯 Python 转换逻辑。

run_mo_sensitivity_analysis 本身需要 NPU 与 Model Optimizer，不在单元测试范围内。
"""
import json

import pytest

from src.aqt.mo_sensitivity import (
    MO_FORMAT_TO_EQUANT,
    _compute_mock_score4_score8,
    _extract_format_name,
    _extract_module_name,
    _extract_mo_results,
    _format_to_mo_label,
    _get_layer_group_name,
    _get_layer_index,
    _map_format_to_equant,
    _save_state_dict_summary,
)


class TestFormatMapping:
    @pytest.mark.parametrize(("recipe_str", "expected"), [
        ("FP8_DEFAULT_CFG(effective-bits: 8.0)", "FP8_DEFAULT_CFG"),
        ("NONE(effective-bits: 16.0)", "NONE"),
        ("INT4_INT8_PER_TOKEN_CFG", "INT4_INT8_PER_TOKEN_CFG"),
        ("lower_case(effective-bits: 8.0)", "NONE"),     # 不以大写字母/数字开头时视为未量化
    ])
    def test_extract_format_name(self, recipe_str, expected):
        assert _extract_format_name(recipe_str) == expected

    @pytest.mark.parametrize(("recipe_str", "expected"), [
        ("INT8_DEFAULT_CFG(effective-bits: 8.0)", "w8a8_default"),
        ("INT8_PER_TOKEN_CFG(effective-bits: 8.0)", "w8a8_dynamic"),
        ("INT4_INT8_PER_TOKEN_CFG(effective-bits: 4.0)", "w4a8_dynamic"),
        ("MXFP8_DEFAULT_CFG(effective-bits: 8.0)", "w8a8_mxfp8"),
        ("MXFP4_DEFAULT_CFG(effective-bits: 4.0)", "w4a4_mxfp4"),
        ("W4A8_MXFP4_MXFP8_CFG(effective-bits: 4.0)", "w4a8_mxfp4"),
        ("W4A8_MXFP4_FP8_CFG(effective-bits: 4.0)", "w4a8_mxfp4_fp8"),
        ("NONE(effective-bits: 16.0)", "float"),
        ("UNKNOWN_CFG(effective-bits: 4.0)", "w8a8_dynamic"),   # 未知格式按 8-bit 动态处理
    ])
    def test_map_format_to_equant(self, recipe_str, expected):
        assert _map_format_to_equant(recipe_str) == expected

    def test_every_equant_format_has_exactly_one_mo_format(self):
        assert sorted(MO_FORMAT_TO_EQUANT.values()) == [
            "float", "w4a4_mxfp4", "w4a8_dynamic", "w4a8_mxfp4", "w4a8_mxfp4_fp8",
            "w8a8_default", "w8a8_dynamic", "w8a8_mxfp8",
        ]
        assert len(set(MO_FORMAT_TO_EQUANT.values())) == len(MO_FORMAT_TO_EQUANT)

    @pytest.mark.parametrize(("equant_format", "expected"), [
        ("w8a8_default", "INT8_DEFAULT_CFG"),
        ("w8a8_dynamic", "INT8_PER_TOKEN_CFG"),
        ("w4a8_dynamic", "INT4_INT8_PER_TOKEN_CFG"),
        ("w8a8_mxfp8", "MXFP8_DEFAULT_CFG"),
        ("w4a4_mxfp4", "MXFP4_DEFAULT_CFG"),
        ("w4a8_mxfp4", "W4A8_MXFP4_MXFP8_CFG"),
        ("w4a8_mxfp4_fp8", "W4A8_MXFP4_FP8_CFG"),
        ("float", "NONE"),
        ("unknown", "INT8_DEFAULT_CFG"),
    ])
    def test_format_to_mo_label(self, equant_format, expected):
        assert _format_to_mo_label(equant_format) == expected


class TestModuleNames:
    def test_extract_module_name(self):
        assert _extract_module_name("model.layers.0.self_attn.q_proj.quant_recipe") == "model.layers.0.self_attn.q_proj"
        assert _extract_module_name("model.layers.0.self_attn.q_proj") == "model.layers.0.self_attn.q_proj"

    def test_get_layer_index(self):
        assert _get_layer_index("model.layers.12.self_attn.o_proj") == 12
        assert _get_layer_index("lm_head") == -1

    @pytest.mark.parametrize(("module_name", "expected"), [
        ("model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.qkv_proj"),
        ("model.layers.0.self_attn.k_proj", "model.layers.0.self_attn.qkv_proj"),
        ("model.layers.0.self_attn.v_proj", "model.layers.0.self_attn.qkv_proj"),
        ("model.layers.0.self_attn.q_a_proj", "model.layers.0.self_attn.qkv_a_proj"),
        ("model.layers.0.self_attn.kv_a_proj_with_mqa", "model.layers.0.self_attn.qkv_a_proj"),
        ("model.layers.0.self_attn.q_b_proj", "model.layers.0.self_attn.q_b_proj"),
        ("model.layers.0.self_attn.o_proj", "model.layers.0.self_attn.o_proj"),
        ("model.layers.0.mlp.gate_proj", "model.layers.0.mlp.gate_up_proj"),
        ("model.layers.0.mlp.up_proj", "model.layers.0.mlp.gate_up_proj"),
        ("model.layers.0.mlp.down_proj", "model.layers.0.mlp.down_proj"),
        ("model.layers.0.mlp.experts.3.gate_proj", "model.layers.0.mlp.experts"),
        ("model.layers.0.mlp.shared_expert.up_proj", "model.layers.0.mlp.shared_expert.gate_up_proj"),
        ("model.layers.0.mlp.shared_expert.down_proj", "model.layers.0.mlp.shared_expert.down_proj"),
        ("model.layers.0.mlp.shared_experts.gate_proj", "model.layers.0.mlp.shared_experts.gate_up_proj"),
        ("model.layers.0.mlp.shared_experts.down_proj", "model.layers.0.mlp.shared_experts.down_proj"),
        ("model.layers.0.linear_attn.in_proj_qkv", "model.layers.0.linear_attn.in_proj_qkvz"),
        ("model.layers.0.linear_attn.in_proj_a", "model.layers.0.linear_attn.in_proj_ba"),
        ("model.layers.0.linear_attn.out_proj", "model.layers.0.linear_attn.out_proj"),
        ("model.layers.0.self_attn.kv_b_proj", "model.layers.0.self_attn.kv_b_proj"),   # 未归组的模块保持原名
        ("lm_head", "lm_head"),
    ])
    def test_get_layer_group_name(self, module_name, expected):
        assert _get_layer_group_name(module_name) == expected


class TestMockScores:
    @pytest.mark.parametrize(("label", "score4_factor", "score8_factor"), [
        ("NONE(effective-bits: 16.0)", 4.0, 2.0),
        ("INT8_DEFAULT_CFG(effective-bits: 8.0)", 2.5, 1.0),
        ("INT8_PER_TOKEN_CFG(effective-bits: 8.0)", 2.5, 1.0),
        ("MXFP8_DEFAULT_CFG(effective-bits: 8.0)", 2.5, 1.0),
        ("INT4_INT8_PER_TOKEN_CFG(effective-bits: 4.0)", 1.0, 1.2),
        ("MXFP4_DEFAULT_CFG(effective-bits: 4.0)", 1.0, 1.5),
        ("W4A8_MXFP4_MXFP8_CFG(effective-bits: 4.0)", 1.0, 1.2),
        ("W4A8_MXFP4_FP8_CFG(effective-bits: 4.0)", 1.0, 1.2),
    ])
    def test_scores_relative_to_the_attribution_score(self, label, score4_factor, score8_factor):
        score4, score8 = _compute_mock_score4_score8(label, 0.2)

        assert (score4, score8) == pytest.approx((0.2 * score4_factor, 0.2 * score8_factor))

    def test_zero_score_uses_a_positive_floor(self):
        assert _compute_mock_score4_score8("INT8_DEFAULT_CFG", 0.0) == pytest.approx((2.5e-6, 1e-6))

    def test_negative_score_is_taken_by_absolute_value(self):
        assert _compute_mock_score4_score8("INT8_DEFAULT_CFG", -0.3) == pytest.approx((0.75, 0.3))

    def test_score4_exceeds_score8_for_every_8_bit_or_float_format(self):
        # 优先队列按 score4 - score8 排序：8-bit / float 层的 4-bit 损伤更大，应优先升级
        for label in ("NONE(x)", "INT8_DEFAULT_CFG(x)", "INT8_PER_TOKEN_CFG(x)", "MXFP8_DEFAULT_CFG(x)"):
            score4, score8 = _compute_mock_score4_score8(label, 0.5)

            assert score4 > score8, label


def make_state_dict():
    return {
        "best": {
            "recipe": {
                "model.layers.0.self_attn.qkv_proj.quant_recipe": "INT4_INT8_PER_TOKEN_CFG(effective-bits: 4.0)",
                "model.layers.0.self_attn.o_proj.quant_recipe": "NONE(effective-bits: 16.0)",
            },
            "predicted_damage": 0.1234,
            "predicted_damage_valid": True,
        },
        "candidate_stats": {
            "model.layers.0.self_attn.qkv_proj.quant_recipe": {
                "module_names": [
                    "model.layers.0.self_attn.q_proj",
                    "model.layers.0.self_attn.k_proj",
                    "model.layers.0.self_attn.v_proj",
                ],
            },
        },
        "damage_model": {
            "as_scores": {"INT4_INT8_PER_TOKEN_CFG": {"model.layers.0.self_attn.qkv_proj.quant_recipe": 0.2}},
            "b": {},
            "completeness": 0.98,
            "valid": True,
            "approximation_flags": [],
        },
    }


class TestExtractMoResults:
    def test_full_extraction(self, tmp_path, eq_log):
        result = _extract_mo_results(make_state_dict(), str(tmp_path))

        assert result["sensitivity_scores"] == {
            "model.layers.0.self_attn.qkv_proj": {"size": 1.0, "score4": 0.2, "score8": pytest.approx(0.24)},
            "model.layers.0.self_attn.o_proj": {"size": 4.0, "score4": 4e-6, "score8": 2e-6},
        }
        assert result["layer_configs"] == {
            "model.layers.0.self_attn.qkv_proj": {"weight_bits": 4, "act_scope": "per_token"},
            "model.layers.0.self_attn.o_proj": {"weight_bits": 16, "act_scope": "per_token"},
        }
        # float 层不出现在 schema 中
        assert result["hybrid_quant_schema"]["w4a8_dynamic"]["include"] == [
            "*model.layers.0.self_attn.qkv_proj*",
            "*model.layers.0.self_attn.q_proj*",
            "*model.layers.0.self_attn.k_proj*",
            "*model.layers.0.self_attn.v_proj*",
        ]
        assert result["hybrid_quant_schema"]["w8a8_dynamic"]["include"] == []
        assert result["mo_recipe"] == {
            "model.layers.0.self_attn.qkv_proj.quant_recipe": "INT4_INT8_PER_TOKEN_CFG(effective-bits: 4.0)",
            "model.layers.0.self_attn.o_proj.quant_recipe": "NONE(effective-bits: 16.0)",
        }
        assert any("predicted_damage: 0.123400" in r.getMessage() for r in eq_log.records)
        assert any("completeness: 0.9800" in r.getMessage() for r in eq_log.records)

    @pytest.mark.parametrize(("recipe", "weight_bits", "act_scope", "size", "schema"), [
        ("INT4_INT8_PER_TOKEN_CFG(effective-bits: 4.0)", 4, "per_token", 1.0, "w4a8_dynamic"),
        ("INT8_DEFAULT_CFG(effective-bits: 8.0)", 8, "per_tensor", 2.0, "w8a8_default"),
        ("INT8_PER_TOKEN_CFG(effective-bits: 8.0)", 8, "per_token", 2.0, "w8a8_dynamic"),
        ("MXFP8_DEFAULT_CFG(effective-bits: 8.0)", 8, "mxfp8", 2.0, "w8a8_mxfp8"),
        ("MXFP4_DEFAULT_CFG(effective-bits: 4.0)", 4, "mxfp4", 1.0, "w4a4_mxfp4"),
        ("W4A8_MXFP4_MXFP8_CFG(effective-bits: 4.0)", 4, "mxfp8", 1.0, "w4a8_mxfp4"),
        ("W4A8_MXFP4_FP8_CFG(effective-bits: 4.0)", 4, "fp8", 1.0, "w4a8_mxfp4_fp8"),
        ("NONE(effective-bits: 16.0)", 16, "per_token", 4.0, None),
    ])
    def test_each_format_is_translated(self, tmp_path, recipe, weight_bits, act_scope, size, schema):
        state_dict = {"best": {"recipe": {"model.layers.0.self_attn.o_proj.quant_recipe": recipe}}}

        result = _extract_mo_results(state_dict, str(tmp_path))

        assert result["layer_configs"] == {"model.layers.0.self_attn.o_proj": {"weight_bits": weight_bits, "act_scope": act_scope}}
        assert result["sensitivity_scores"]["model.layers.0.self_attn.o_proj"]["size"] == size
        listed = [name for names in result["hybrid_quant_schema"].values() for name in names["include"]]
        assert listed == ([] if schema is None else ["*model.layers.0.self_attn.o_proj*"])
        if schema is not None:
            assert result["hybrid_quant_schema"][schema]["include"] == ["*model.layers.0.self_attn.o_proj*"]

    def test_empty_state_dict(self, tmp_path):
        result = _extract_mo_results({}, str(tmp_path))

        assert result == {
            "sensitivity_scores": {}, "layer_configs": {}, "mo_recipe": {},
            "hybrid_quant_schema": {name: {"include": [], "exclude": []} for name in (
                "w4a8_dynamic", "w8a8_default", "w8a8_dynamic", "w8a8_mxfp8", "w4a4_mxfp4",
                "w4a8_mxfp4", "w4a8_mxfp4_fp8",
            )},
        }

    def test_unknown_mo_format_is_treated_as_w8a8_dynamic(self, tmp_path):
        state_dict = {"best": {"recipe": {"model.layers.0.self_attn.o_proj.quant_recipe": "INT4_AWQ_CFG(effective-bits: 4.0)"}}}

        result = _extract_mo_results(state_dict, str(tmp_path))

        assert result["layer_configs"]["model.layers.0.self_attn.o_proj"] == {"weight_bits": 8, "act_scope": "per_token"}

    def test_approximation_flags_are_logged_as_warning(self, tmp_path, eq_log):
        state_dict = make_state_dict()
        state_dict["damage_model"]["approximation_flags"] = ["kappa_truncated"]

        _extract_mo_results(state_dict, str(tmp_path))

        assert any("Approximation flags" in r.getMessage() and r.levelname == "WARNING" for r in eq_log.records)


class TestSaveStateDictSummary:
    def test_summary_is_json_serializable(self, tmp_path):
        path = str(tmp_path / "nested" / "summary.json")
        state_dict = make_state_dict()
        state_dict["best"]["constraints"] = {"effective_bits": 8}
        state_dict["best"]["score"] = object()            # 不可序列化的对象用 default=str 兜底
        state_dict["candidate_stats"]["group"] = {
            "formats": [object()], "scores": [1.0], "raw_scores": [1.0], "costs": [1], "module_names": ["a"],
        }
        state_dict["damage_model"].update({"link": object(), "f_corner": 1.0, "c": 2.0, "kappa": 0.5})

        _save_state_dict_summary(state_dict, path)

        with open(path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        assert summary["best"]["constraints"] == {"effective_bits": 8}
        assert summary["best"]["predicted_damage"] == 0.1234
        assert summary["damage_model"]["completeness"] == 0.98
        assert summary["damage_model"]["approximation_flags"] == []
        assert summary["candidate_stats_summary"]["group"]["module_names"] == ["a"]
        assert len(summary["candidate_stats_summary"]["group"]["formats"]) == 1

    def test_state_dict_without_damage_model(self, tmp_path):
        path = str(tmp_path / "summary.json")

        _save_state_dict_summary({"best": {}}, path)

        with open(path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        assert summary == {
            "best": {
                "recipe": {}, "constraints": {}, "score": None, "is_satisfied": None,
                "predicted_damage": None, "predicted_damage_valid": None,
            },
            "candidate_stats_summary": {},
        }
