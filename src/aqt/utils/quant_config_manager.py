import fnmatch
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any
from ...utils.logger import logger

from ..sensitivity import (
    get_layer_sensitivity_group_mapping,
    get_subset_layer_names,
)


@dataclass
class QuantLayerConfig:
    weight_bits: int
    act_bits: int
    group_size: int
    act_scope: str = "per_token"


class QuantLayerConfigManager:
    def __init__(
        self,
        num_experts: int,
        num_layers: int,
        sensitivity_scores: Dict[str, Any] = None,
        layer_configs: Dict[str, Any] = None,
        initial_configs_rules: List[Dict[str, str]] = None,
    ) -> None:
        # 补充 skip 的 layer name
        self.skips = {"embed_tokens", "mlp.gate.", "lm_head", "mlp.shared_expert_gate", "model.norm", "indexer"}
        self.layer_names = sensitivity_scores.keys()
        self.num_experts = num_experts
        self.num_layers = num_layers
        self.sensitivity_scores = sensitivity_scores
        self.layer_configs = layer_configs or {}
        self.initial_configs_rules = initial_configs_rules or []
        self.cfg: Dict[str, QuantLayerConfig] = self._init_layer_quant_configs()

    def _init_layer_quant_configs(self) -> Dict[str, QuantLayerConfig]:
        """
        Initialize the quantization configuration for all layers.
        """
        cfg = {}
        for name in self.layer_names:
            cfg[name] = self._determine_layer_config(name)
        return cfg

    def _determine_layer_config(self, name: str) -> QuantLayerConfig:
        """
        Determine the specific weight/activation configuration for a single layer 
        based on priority: Skips > Existing State > Regex Rules > Sensitivity Heuristic > Default.
        """
        # 1. Skip layers (Fixed Float16/BFloat16)
        if any([i in name for i in self.skips]):
            return QuantLayerConfig(weight_bits=16, act_bits=16, group_size=0, act_scope="per_token")
        
        # 2. Stateful Upgrade (Loading existing configuration from a previous trial)
        if name in self.layer_configs:
            state = self.layer_configs[name]
            w_bits = state["weight_bits"]
            act_scope = state["act_scope"]
            # MO 产物 (mo_layer_configs.json) 的 W4A8 MX 中间档: weight_bits=4 + act_scope=mxfp8/fp8
            # (对应 MO 的 W4A8_MXFP4_MXFP8_CFG / W4A8_MXFP4_FP8_CFG)。act_bits 按档位补齐:
            # mxfp4→4, 其余 4-bit 档→8。
            if w_bits == 4:
                act_bits = 4 if act_scope == "mxfp4" else 8
            elif w_bits == 8:
                act_bits = 8
            else:
                act_bits = 16
            return QuantLayerConfig(
                weight_bits=w_bits,
                act_bits=act_bits,
                group_size=0,
                act_scope=act_scope
            )

        # 3. Flexible Initial Config Rules (Regex based)
        for rule in self.initial_configs_rules:
            reg = rule.get("regex")
            cfg_name = rule.get("config")
            if reg and re.match(reg, name):
                if cfg_name == "w4a8_dynamic":
                    return QuantLayerConfig(weight_bits=4, act_bits=8, group_size=0, act_scope="per_token")
                elif cfg_name == "w8a8_dynamic":
                    return QuantLayerConfig(weight_bits=8, act_bits=8, group_size=0, act_scope="per_token")
                elif cfg_name == "w8a8_default":
                    return QuantLayerConfig(weight_bits=8, act_bits=8, group_size=0, act_scope="per_tensor")
                elif cfg_name == "w8a8_mxfp8":
                    # A5/A6: 权重+激活 MXFP8
                    return QuantLayerConfig(weight_bits=8, act_bits=8, group_size=0, act_scope="mxfp8")
                elif cfg_name == "w4a4_mxfp4":
                    # A5/A6: 权重+激活 MXFP4 (仅 950 系列)
                    return QuantLayerConfig(weight_bits=4, act_bits=4, group_size=0, act_scope="mxfp4")
                elif cfg_name == "w4a8_mxfp4":
                    # A5/A6: 权重 MXFP4 + 激活 MXFP8 (W4A8 MX 中间档, msmodelslim W4A8_MXFP)
                    return QuantLayerConfig(weight_bits=4, act_bits=8, group_size=0, act_scope="mxfp8")
                elif cfg_name == "w4a8_mxfp4_fp8":
                    # A5/A6: 权重 MXFP4 + 激活 FP8 E4M3 per-tensor (MO 的 W4A8_MXFP4_FP8_CFG)
                    return QuantLayerConfig(weight_bits=4, act_bits=8, group_size=0, act_scope="fp8")
                elif cfg_name == "float":
                    return QuantLayerConfig(weight_bits=16, act_bits=16, group_size=0, act_scope="per_token")

        # 4. Efficiency Heuristic (First Trial: Choosing between W4 and W8 based on MSE)
        if name in self.sensitivity_scores:
            data = self.sensitivity_scores[name]
            score4 = data.get("score4")
            score8 = data.get("score8")
            if score4 < score8:
                return QuantLayerConfig(weight_bits=4, act_bits=8, group_size=0, act_scope="per_token")
            else:
                return QuantLayerConfig(weight_bits=8, act_bits=8, group_size=0, act_scope="per_tensor")
            
        # 5. Global Default (Standard W8 Dynamic)
        return QuantLayerConfig(weight_bits=8, act_bits=8, group_size=0, act_scope="per_token")

    def create_quant_layers_mapping(self) -> Dict[str, str]:
        layers_quant_mapping = {}
        for layer_name, layer_cfg in self.cfg.items():
            if layer_cfg.weight_bits == 16:
                layers_quant_mapping[layer_name] = "float"
            elif layer_cfg.weight_bits == 8:
                if layer_cfg.act_scope == "per_token":
                    layers_quant_mapping[layer_name] = "w8a8_dynamic"
                elif layer_cfg.act_scope == "mxfp8":
                    layers_quant_mapping[layer_name] = "w8a8_mxfp8"
                else:
                    layers_quant_mapping[layer_name] = "w8a8_default"
            elif layer_cfg.weight_bits == 4:
                if layer_cfg.act_scope == "mxfp4":
                    layers_quant_mapping[layer_name] = "w4a4_mxfp4"
                elif layer_cfg.act_scope == "mxfp8":
                    # W4A8 MX 中间档: 权重 MXFP4 + 激活 MXFP8 (msmodelslim W4A8_MXFP)
                    layers_quant_mapping[layer_name] = "w4a8_mxfp4"
                elif layer_cfg.act_scope == "fp8":
                    # W4A8: 权重 MXFP4 + 激活 FP8 E4M3 per-tensor
                    layers_quant_mapping[layer_name] = "w4a8_mxfp4_fp8"
                else:
                    layers_quant_mapping[layer_name] = "w4a8_dynamic"
            else:
                raise NotImplementedError

        # MoE 一致性约束：vLLM-Ascend 的 shared expert 执行路径
        # (AscendSharedExperts._select_mlp_path) 按 routed experts 的 quant_type 整层
        # 选择执行路径，并把 tuple 输入传给 shared expert 的 down_proj；若同一 MoE 层
        # 内 shared expert 与 routed experts 档位不同（如 shared=W4A4、routed=W4A8），
        # down_proj 挂的是与 routed 不同的 scheme（W4A4 的 apply 不接受 tuple）→ 起服
        # 崩溃 "'tuple' object has no attribute 'shape'"。因此落地时强制
        # mlp.shared_expert.* 与同层 mlp.experts 档位对齐（以 routed experts 为准，
        # MO 分析给 shared expert 的独立选档仅作参考）。
        _align_shared_expert_with_routed(layers_quant_mapping)

        return layers_quant_mapping


def _align_shared_expert_with_routed(layers_quant_mapping: Dict[str, str]) -> None:
    """将每层 mlp.shared_expert.* 的档位对齐到同层 mlp.experts 的档位。"""
    import re as _re
    routed_by_layer = {}
    for name, fmt in layers_quant_mapping.items():
        m = _re.match(r"(.*layers\.\d+)\.mlp\.experts", name)
        if m:
            routed_by_layer.setdefault(m.group(1), fmt)
    for name, fmt in list(layers_quant_mapping.items()):
        m = _re.match(r"(.*layers\.\d+)\.mlp\.shared_expert", name)
        if m:
            routed_fmt = routed_by_layer.get(m.group(1))
            if routed_fmt and routed_fmt != fmt:
                logger.info(
                    f"MoE consistency: align {name} {fmt} -> {routed_fmt} "
                    "(shared expert follows routed experts' format)"
                )
                layers_quant_mapping[name] = routed_fmt


def _get_re_format(layer_names: List[str]) -> List[str]:
    if not layer_names:
        return []

    numbers = []
    first_name = layer_names[0]
    pattern = r"(.*?layers\.)(\d+)(\..*)"
    match = re.match(pattern, first_name)
    
    if not match:
        return []
    
    prefix = match.group(1)
    suffix = match.group(3)

    for name in layer_names:
        num_match = re.match(pattern, name)
        if num_match:
            numbers.append(num_match.group(2))

    num_str = "|".join(numbers)
    result = f"re:.*{prefix}({num_str}){suffix}.*"

    if "mlp.experts" in result:
        results = [result + proj for proj in [".gate_proj.*", ".up_proj.*", ".down_proj.*"]]
    else:
        results = [result]
    return results


def _sort_mapping(mapping: Dict[str, Dict[str, List[str]]]) -> Dict[str, Dict[str, List[str]]]:
    # 输出必须是输入的规范形（与 dict 插入顺序、进程哈希种子都无关）：
    # engine.py 的收敛检测按字节比较前后两轮的 hybrid_quant_schema_re.json，
    # 顺序抖动会让同一份配置看起来不同，检测失效。
    sorted_mapping = {}
    for outer_key in sorted(mapping.keys()):
        list_sorted = {k: sorted(v) for k, v in mapping[outer_key].items()}
        sorted_pairs = sorted(list_sorted.items(), key=lambda x: (len(x[1]), x[0]))
        sorted_inner = dict(sorted_pairs)
        sorted_mapping[outer_key] = sorted_inner
    return sorted_mapping


# 敏感度分析（MO / MSE）使用的层名前缀，与 TRANSFORMER_LAYER_PATTERNS 一致。
# MO 敏感度分析用 AutoModelForCausalLM 加载纯文本模型，模块名形如 model.layers.N.*
_ANALYSIS_LAYER_PREFIX = "model.layers"
# VLM checkpoint（architectures=*ForConditionalGeneration，如 Qwen3.5）落盘权重的文本侧前缀。
# msmodelslim 的 adapter 按 architectures 加载完整多模态模型，模块名即为此形式。
_VLM_LAYER_PREFIX = "model.language_model.layers"


def _to_analysis_name(name: str) -> str:
    """把层名归一化到敏感度分析的命名空间（model.layers.*），只用于与模式表匹配。"""
    return name.replace(_VLM_LAYER_PREFIX, _ANALYSIS_LAYER_PREFIX)


def _to_target_name(name: str, is_mm: bool) -> str:
    """把层名转换成量化器（msmodelslim）侧的命名空间。"""
    if is_mm:
        return name.replace(_ANALYSIS_LAYER_PREFIX, _VLM_LAYER_PREFIX)
    return name


def compress_hybrid_quant_schema(cfg: Dict[str, str], is_mm: bool = False) -> Tuple[Dict[str, str], Dict[str, str]]:
    """把 {层组名: 量化方案} 压缩成 {量化方案: {"include": [...], "exclude": [...]}}。

    输出的 include/exclude 是给 msmodelslim 用的模块名模式，因此命名空间以量化器为准：
    is_mm=True（VLM checkpoint）时输出 model.language_model.layers.*，否则输出 model.layers.*。
    匹配模式表则一律在分析侧命名空间（model.layers.*）进行——MO (aumann_shapley) 路径的层名
    本身不带 language_model 前缀，若先改写再匹配会全部匹配不上并抛 ValueError。
    """
    mapping = {}
    layer_mapping = get_layer_sensitivity_group_mapping()
    for layer_name, quant_schema in cfg.items():
        subset_names = get_subset_layer_names(layer_name, layer_mapping)
        if not subset_names:
            # 无 subset 可展开的层，跳过，不进入 schema 压缩：
            #  - lm_head / embed_tokens / model.norm：_determine_layer_config 的 skips 分支已强制 float；
            #  - linear_attn.conv1d：不在 skips 里（配置仍取自 layer_configs），但没有任何 include 模式覆盖它，
            #    msmodelslim 不会处理，保持原精度（实测产物中无 weight_scale）。
            continue
        for raw_name in subset_names:
            subset_name = _to_analysis_name(raw_name)
            for pattern in TRANSFORMER_LAYER_PATTERNS:
                if fnmatch.fnmatchcase(subset_name, pattern):
                    if pattern == "*":
                        continue
                    pattern_ = _to_target_name(pattern, is_mm)
                    if pattern_ not in mapping:
                        mapping[pattern_] = {}
                    if quant_schema not in mapping[pattern_]:
                        mapping[pattern_][quant_schema] = []
                    mapping[pattern_][quant_schema].append(_to_target_name(subset_name, is_mm))
                    break
            else:
                raise ValueError(f"Layer {subset_name} not found in any pattern")

    mapping = _sort_mapping(mapping)
    # sorted(...)：不能用 set，set 的迭代顺序随进程哈希种子变化，会改变输出 JSON 的键顺序
    quant_schemas_all = sorted(set(cfg.values()))

    output = {k: {"include": [], "exclude": []} for k in quant_schemas_all}
    for pattern, pattern_mapping in mapping.items():
        if not pattern_mapping:
            continue
        elif len(pattern_mapping) == 1:
            quant_schema = list(pattern_mapping.keys())[0]
            output[quant_schema]["include"].append("*" + pattern + "*")
        else:
            quant_schemas = list(pattern_mapping.keys())
            for quant_schema in quant_schemas[:-1]:
                for layer_name in pattern_mapping[quant_schema]:
                    output[quant_schema]["include"].append("*" + layer_name + "*")
                    output[quant_schemas[-1]]["exclude"].append("*" + layer_name + "*")
            output[quant_schemas[-1]]["include"].append("*" + pattern + "*")

    output_re = {k: [] for k in quant_schemas_all}
    for quant_schema in quant_schemas_all:
        for pattern in mapping.keys():
            if quant_schema in mapping[pattern]:
                for re_names in _get_re_format(mapping[pattern][quant_schema]):
                    output_re[quant_schema].append(re_names)
    
    if "float" in quant_schemas_all:
        del output["float"]
        del output_re["float"]
    return output, output_re


TRANSFORMER_LAYER_PATTERNS = [
    # self attn
    "model.layers.*.self_attn.q_proj",
    "model.layers.*.self_attn.q_a_proj",
    "model.layers.*.self_attn.q_b_proj",
    "model.layers.*.self_attn.k_proj",
    "model.layers.*.self_attn.v_proj",
    "model.layers.*.self_attn.kv_a_proj_with_mqa",
    # "model.layers.*.self_attn.kv_b_proj",
    "model.layers.*.self_attn.o_proj",
    # linear attn
    "model.layers.*.linear_attn.in_proj_qkvz",
    "model.layers.*.linear_attn.in_proj_ba",
    "model.layers.*.linear_attn.in_proj_qkv",
    "model.layers.*.linear_attn.in_proj_z",
    "model.layers.*.linear_attn.in_proj_b",
    "model.layers.*.linear_attn.in_proj_a",
    "model.layers.*.linear_attn.out_proj",

    # mlp
    "model.layers.*.mlp.shared_expert.up_proj",
    "model.layers.*.mlp.shared_expert.gate_proj",
    "model.layers.*.mlp.shared_expert.down_proj",
    "model.layers.*.mlp.shared_experts.up_proj",
    "model.layers.*.mlp.shared_experts.gate_proj",
    "model.layers.*.mlp.shared_experts.down_proj",
    "model.layers.*.mlp.experts",
    # "model.layers.*.mlp.experts.*.up_proj",
    # "model.layers.*.mlp.experts.*.gate_proj",
    # "model.layers.*.mlp.experts.*.down_proj",
    "model.layers.*.mlp.up_proj",
    "model.layers.*.mlp.gate_proj",
    "model.layers.*.mlp.down_proj",
    # rest
    "*",
]