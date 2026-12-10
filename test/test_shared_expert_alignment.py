import pytest
from src.aqt.utils.quant_config_manager import _align_shared_expert_with_routed


class TestSharedExpertAlignment:
    def test_shared_expert_follows_routed_experts(self):
        m = {
            "model.layers.5.mlp.experts": "w4a8_mxfp4",
            "model.layers.5.mlp.shared_expert.gate_up_proj": "w4a4_mxfp4",
            "model.layers.5.mlp.shared_expert.down_proj": "w4a4_mxfp4",
            "model.layers.6.mlp.experts": "w4a4_mxfp4",
            "model.layers.6.mlp.shared_expert.down_proj": "w4a4_mxfp4",
        }
        _align_shared_expert_with_routed(m)
        # layer5: shared follows routed W4A8
        assert m["model.layers.5.mlp.shared_expert.gate_up_proj"] == "w4a8_mxfp4"
        assert m["model.layers.5.mlp.shared_expert.down_proj"] == "w4a8_mxfp4"
        # layer6: already aligned, unchanged
        assert m["model.layers.6.mlp.shared_expert.down_proj"] == "w4a4_mxfp4"

    def test_no_routed_experts_leaves_shared_alone(self):
        m = {
            "model.layers.0.mlp.shared_expert.down_proj": "w4a4_mxfp4",
            "model.layers.0.self_attn.q_proj": "w8a8_dynamic",
        }
        _align_shared_expert_with_routed(m)
        assert m["model.layers.0.mlp.shared_expert.down_proj"] == "w4a4_mxfp4"

    def test_non_moe_layers_untouched(self):
        m = {
            "model.layers.0.linear_attn.out_proj": "w4a4_mxfp4",
            "model.layers.0.mlp.experts": "w4a8_mxfp4",
        }
        _align_shared_expert_with_routed(m)
        assert m["model.layers.0.linear_attn.out_proj"] == "w4a4_mxfp4"
