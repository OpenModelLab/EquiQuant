"""
Model Optimizer 敏感度分析模块。

调用 `mtq.auto_quantize(method="aumann_shapley")` 完成敏感度分析，
将其输出转换为 EquiQuant 期望的 `sensitivity_scores.json` 格式，
同时可直接生成首 trial 的 `hybrid_quant_schema.json`。

核心设计：
- auto_quantize 只做敏感度分析 + 最优配置搜索，不做实际量化（Ascend 不兼容）
- 输出的 per-group 归因分数转换为 score4/score8 格式供 AQT 优先队列使用
- 输出的最优混合精度配置转换为 hybrid_quant_schema 供 ModelSlim/LLMCompressor 使用
"""

import json
import os
import re
import traceback
from typing import Dict, Any, Optional, Tuple

from ..utils.logger import logger


# Model Optimizer 量化格式名 → EquiQuant 量化方案名 的映射
# EquiQuant 部署在 Ascend NPU 上，量化器为 ModelSlim/LLMCompressor。
# 格式映射按配置参数语义对齐（非按名称）：
# - INT8_DEFAULT_CFG: 权重 per-channel INT8 + 激活 per-tensor INT8 (静态) → w8a8_default
# - INT8_PER_TOKEN_CFG: 权重 per-channel INT8 + 激活 per-token INT8 (动态) → w8a8_dynamic
# - INT4_AWQ_CFG: 权重 INT4 AWQ + 激活 per-token INT8 → w4a8_dynamic
# - MXFP8_DEFAULT_CFG: 权重+激活 MXFP8 (动态块量化) → w8a8_mxfp8
# - MXFP4_DEFAULT_CFG: 权重+激活 MXFP4 (动态块量化) → w4a4_mxfp4 (仅 A5/A6)
# - W4A8_MXFP4_MXFP8_CFG: 权重 MXFP4 + 激活 MXFP8 → w4a8_mxfp4 (仅 A5/A6 中间档)
# - W4A8_MXFP4_FP8_CFG: 权重 MXFP4 + 激活 FP8 E4M3 per-tensor → w4a8_mxfp4_fp8 (仅 A5/A6)
# EquiQuant 支持的方案: float, w4a8_dynamic, w8a8_default, w8a8_dynamic, w8a8_mxfp8, w4a4_mxfp4, w4a8_mxfp4, w4a8_mxfp4_fp8
MO_FORMAT_TO_EQUANT: Dict[str, str] = {
    # 8-bit 静态 (per-tensor 激活) → w8a8_default
    "INT8_DEFAULT_CFG": "w8a8_default",
    # 8-bit 动态 (per-token 激活) → w8a8_dynamic
    "INT8_PER_TOKEN_CFG": "w8a8_dynamic",
    # 4-bit (权重 INT4 minmax, 激活 INT8 per-token) → w4a8_dynamic
    "INT4_INT8_PER_TOKEN_CFG": "w4a8_dynamic",
    # MXFP8 → w8a8_mxfp8
    "MXFP8_DEFAULT_CFG": "w8a8_mxfp8",
    # 4-bit MX (权重+激活 MXFP4) → w4a4_mxfp4 (仅 A5/A6/950 系列)
    "MXFP4_DEFAULT_CFG": "w4a4_mxfp4",
    # W4A8 MX (权重 MXFP4 + 激活 MXFP8) → w4a8_mxfp4 (仅 A5/A6/950 系列)
    "W4A8_MXFP4_MXFP8_CFG": "w4a8_mxfp4",
    # W4A8 (权重 MXFP4 + 激活 FP8 E4M3 per-tensor 静态) → w4a8_mxfp4_fp8
    # (仅 A5/A6/950 系列; 上游 preset w4a8_mxfp4_fp8.yaml)。
    "W4A8_MXFP4_FP8_CFG": "w4a8_mxfp4_fp8",
    # 未量化
    "NONE": "float",
}


def _extract_format_name(recipe_str: str) -> str:
    """从 QuantRecipe 的字符串表示中提取格式名。

    例: "FP8_DEFAULT_CFG(effective-bits: 8.0)" → "FP8_DEFAULT_CFG"
        "NONE(effective-bits: 16.0)" → "NONE"
    """
    match = re.match(r"^([A-Z0-9_]+)", recipe_str)
    if match:
        return match.group(1)
    return "NONE"


def _map_format_to_equant(recipe_str: str) -> str:
    """将 Model Optimizer 格式名映射为 EquiQuant 量化方案名。"""
    fmt_name = _extract_format_name(recipe_str)
    return MO_FORMAT_TO_EQUANT.get(fmt_name, "w8a8_dynamic")


def _extract_module_name(hparam_name: str) -> str:
    """从 hparam_name 中提取模块名。

    例: "model.layers.0.self_attn.q_proj.quant_recipe" → "model.layers.0.self_attn.q_proj"
    """
    if hparam_name.endswith(".quant_recipe"):
        return hparam_name[: -len(".quant_recipe")]
    return hparam_name


def _get_layer_index(module_name: str) -> int:
    """从模块名中提取层索引。"""
    match = re.search(r"layers\.(\d+)\.", module_name)
    if match:
        return int(match.group(1))
    return -1


def _get_layer_group_name(module_name: str) -> str:
    """将模块名转换为 EquiQuant 敏感度分组名。

    EquiQuant 的敏感度分组格式: "model.layers.{idx}.{group_name}"
    其中 group_name 与 sensitivity.py 中的 get_layer_sensitivity_group_mapping 对应。

    例: "model.layers.0.self_attn.q_proj" → "model.layers.0.self_attn.qkv_proj"
        "model.layers.0.self_attn.k_proj" → "model.layers.0.self_attn.qkv_proj"
        "model.layers.0.self_attn.v_proj" → "model.layers.0.self_attn.qkv_proj"
        "model.layers.0.self_attn.o_proj" → "model.layers.0.self_attn.o_proj"
        "model.layers.0.mlp.gate_proj" → "model.layers.0.mlp.gate_up_proj"
        "model.layers.0.mlp.up_proj" → "model.layers.0.mlp.gate_up_proj"
        "model.layers.0.mlp.down_proj" → "model.layers.0.mlp.down_proj"
    """
    # 提取 layer 索引和子模块路径
    match = re.match(r"^(.*?layers\.\d+\.)(.*)", module_name)
    if not match:
        return module_name
    prefix = match.group(1)
    suffix = match.group(2)

    # 映射子模块到敏感度分组
    if suffix in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
        group = "self_attn.qkv_proj"
    elif suffix in ("self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa"):
        group = "self_attn.qkv_a_proj"
    elif suffix == "self_attn.q_b_proj":
        group = "self_attn.q_b_proj"
    elif suffix == "self_attn.o_proj":
        group = "self_attn.o_proj"
    elif suffix in ("mlp.gate_proj", "mlp.up_proj"):
        group = "mlp.gate_up_proj"
    elif suffix == "mlp.down_proj":
        group = "mlp.down_proj"
    elif suffix.startswith("mlp.experts"):
        group = "mlp.experts"
    elif suffix.startswith("mlp.shared_expert.gate_proj") or suffix.startswith(
        "mlp.shared_expert.up_proj"
    ):
        group = "mlp.shared_expert.gate_up_proj"
    elif suffix.startswith("mlp.shared_expert.down_proj"):
        group = "mlp.shared_expert.down_proj"
    elif suffix.startswith("mlp.shared_experts.gate_proj") or suffix.startswith(
        "mlp.shared_experts.up_proj"
    ):
        group = "mlp.shared_experts.gate_up_proj"
    elif suffix.startswith("mlp.shared_experts.down_proj"):
        group = "mlp.shared_experts.down_proj"
    elif suffix in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"):
        group = "linear_attn.in_proj_qkvz"
    elif suffix in ("linear_attn.in_proj_b", "linear_attn.in_proj_a"):
        group = "linear_attn.in_proj_ba"
    elif suffix == "linear_attn.out_proj":
        group = "linear_attn.out_proj"
    else:
        group = suffix

    return f"{prefix}{group}"


def _compute_mock_score4_score8(
    format_label: str, as_score: float
) -> Tuple[float, float]:
    """根据 Model Optimizer 的格式和归因分数，估算 EquiQuant 的 score4/score8。

    EquiQuant 的优先队列用 score4/score8 的差值来决定升级优先级：
    - score4: 4-bit 量化的敏感度
    - score8: 8-bit 量化的敏感度
    - 差值越大 → 4-bit 损伤越大 → 该层更需要从 4-bit 升级到 8-bit

    Model Optimizer 的 as_score 是 per-(group, format) 的归因分数（nats/token），
    值越大表示该格式对该层的损伤越大。

    策略：根据选中的格式反推 score4/score8 的相对大小
    - 如果选中 8-bit 格式 → score4 >> score8（4-bit 损伤大，所以选了 8-bit）
    - 如果选中 4-bit 格式 → score4 ≈ score8 或 score4 < score8（4-bit 够用）
    - 如果选中 float → score4 >> score8（两层损伤都大）
    """
    equant_format = _map_format_to_equant(format_label)

    # 基础分：用归因分数的绝对值作为 8-bit 分数
    # as_score 可能是 0（未量化时）或正数
    base_score = max(abs(as_score), 1e-6)

    if equant_format == "float":
        # 该层最终选择 float，说明 4-bit 和 8-bit 都很敏感
        score8 = base_score * 2.0
        score4 = base_score * 4.0
    elif equant_format in ("w8a8_dynamic", "w8a8_default", "w8a8_mxfp8"):
        # 该层选了 8-bit (含 MXFP8)，说明 4-bit 损伤显著大于 8-bit
        score8 = base_score
        score4 = base_score * 2.5
    elif equant_format == "w4a8_dynamic":
        # 该层选了 4-bit，说明 4-bit 损伤可接受
        score8 = base_score * 1.2
        score4 = base_score
    elif equant_format == "w4a4_mxfp4":
        # 该层选了 4-bit MXFP4 (仅 A5/A6)，说明 4-bit MX 损伤可接受
        score8 = base_score * 1.5
        score4 = base_score
    elif equant_format == "w4a8_mxfp4":
        # 该层选了 W4A8 MX 中间档 (仅 A5/A6)：权重同为 4-bit (成本与 w4a4 相同)，
        # 激活升级为 8-bit 浮点，说明 4-bit 激活损伤大于权重损伤
        score8 = base_score * 1.2
        score4 = base_score
    elif equant_format == "w4a8_mxfp4_fp8":
        # 该层选了 W4A8 MXFP4+FP8 (仅 A5/A6)：语义与 w4a8_mxfp4 相同
        # (权重 4-bit 可接受, 激活 8-bit 浮点)
        score8 = base_score * 1.2
        score4 = base_score
    else:
        score8 = base_score
        score4 = base_score * 2.0

    return score4, score8


def run_mo_sensitivity_analysis(
    model_path: str,
    calib_data_path: str,
    save_dir: str,
    sensitivity_scores_save_path: str,
    mo_config: Dict[str, Any],
    disabled_layers: Optional[list] = None,
    reuse_damage_model: bool = False,
    cached_state_dict: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """调用 Model Optimizer 的 auto_quantize 进行敏感度分析。

    Args:
        model_path: 基础模型路径
        calib_data_path: 校准数据路径
        save_dir: 结果保存目录
        sensitivity_scores_save_path: 敏感度分数保存路径
        mo_config: Model Optimizer 配置字典，包含:
            - mo_method: 敏感度分析方法 ("aumann_shapley" 或 "gradient")
            - mo_search_space: 搜索空间 (如 "int8,int4_awq")
            - mo_effective_bits: 有效比特约束
            - mo_num_path_nodes: 路径节点数 (仅 aumann_shapley)
            - mo_batch_size: 批大小
            - mo_device: 设备 (如 "npu")
            - mo_visible_devices: 可见设备
        disabled_layers: 禁用量化的层列表
        reuse_damage_model: 若 True，跳过模型加载与前向+反向敏感度分析，
            直接复用 cached_state_dict 中的 damage_model/as_scores，
            仅以新的 effective_bits 重新求解 ILP/LP 选型。
            方案B: 精度不达标时调大 effective_bits 重求解，避免重跑敏感度。
        cached_state_dict: 上一次 auto_quantize 返回的 state_dict，
            仅在 reuse_damage_model=True 时使用。

    Returns:
        包含敏感度分数和混合量化配置的字典，或 None（失败时）
    """
    import torch
    from collections import defaultdict
    import gc

    # ASCEND_RT_VISIBLE_DEVICES 必须在 import torch_npu 之前设置！
    # torch_npu import 时会初始化 NPU 运行时并按可见卡列表建立逻辑设备映射，
    # 若环境变量在 import 之后才设置，运行时已按全部物理卡初始化，
    # 后续 device_map="auto" 的逻辑卡号与 dataloader 的 .to("npu:0") 不一致，
    # 导致 LazySetDevice 报 "Failed to start the device" (error code 507033)。
    device = mo_config.get("mo_device", "npu")
    visible_devices = str(mo_config.get("mo_visible_devices", "0"))
    logger.info(f"===============The value of visible_devices is: {visible_devices}")
    if device == "cpu":
        device_str = "cpu"
        device_map = "cpu"
    else:
        device_ids = [d.strip() for d in visible_devices.split(",") if d.strip()]
        if "ASCEND_RT_VISIBLE_DEVICES" not in os.environ and device_ids:
            os.environ["ASCEND_RT_VISIBLE_DEVICES"] = visible_devices
            logger.info(f"Set ASCEND_RT_VISIBLE_DEVICES={visible_devices} for MO analysis.")
        # 多卡 backward 时 NPU 异步执行导致跨卡 event handle 在使用前被销毁 (EE1017)。
        # ASCEND_LAUNCH_BLOCKING=1 强制同步执行，消除异步 event 生命周期问题。
        # 代价是性能下降（约2-3倍慢），但能避免 backward 崩溃。
        # 必须在 import torch_npu 之前设置，与 ASCEND_RT_VISIBLE_DEVICES 同理。
        if len(device_ids) > 1:
            if "ASCEND_LAUNCH_BLOCKING" not in os.environ:
                os.environ["ASCEND_LAUNCH_BLOCKING"] = "1"
                logger.info(
                    "Set ASCEND_LAUNCH_BLOCKING=1 for multi-card backward sync "
                    "(prevents EE1017 event handle destruction)."
                )
            device_str = f"{device}:0"
            device_map = "auto"
            logger.info(
                f"Multi-{device} mode: visible_devices={visible_devices}, "
                f"using device_map='auto' for model sharding across {len(device_ids)} cards."
            )
        else:
            # 单卡模式：ASCEND_RT_VISIBLE_DEVICES 设置后，物理卡号被映射为逻辑卡号0。
            # 例如 visible_devices="6" → 物理卡6变为逻辑卡0，device_map 必须用 "npu:0"。
            device_str = f"{device}:0"
            device_map = device_str
            logger.info(
                f"Single-{device} mode: visible_devices={visible_devices} (physical), "
                f"using device_map='{device_map}' (logical id 0)."
            )

    import torch_npu  # noqa: F401  # 确保 NPU 后端注册（必须在 ASCEND_RT_VISIBLE_DEVICES 之后）
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import modelopt.torch.quantization as mtq
    import modelopt.torch.opt as mto
    from modelopt.torch.utils.dataset_utils import get_dataset_dataloader
    from ..aqt.utils.common import seed_everything

    logger.info("=" * 60)
    logger.info("Starting Model Optimizer sensitivity analysis")
    logger.info(f"  method: {mo_config.get('mo_method', 'aumann_shapley')}")
    logger.info(f"  search_space: {mo_config.get('mo_search_space', 'int8,int4_awq')}")
    logger.info(f"  effective_bits: {mo_config.get('mo_effective_bits', 6.0)}")
    logger.info(f"  reuse_damage_model: {reuse_damage_model}")
    logger.info("=" * 60)

    # 设置随机种子
    seed_everything(42)
    mto.enable_huggingface_checkpointing()

    # 量化格式映射
    # 搜索空间按 NPU 卡型号自动选择（通过 npu_type 配置项），
    # 也可通过 mo_search_space 手动指定。
    # 格式说明:
    # - int8:           INT8_DEFAULT_CFG   → w8a8_default (静态, per-tensor 激活)
    # - int8_per_token:  INT8_PER_TOKEN_CFG → w8a8_dynamic (动态, per-token 激活)
    # - int4_int8_per_token: INT4_INT8_PER_TOKEN_CFG → w4a8_dynamic (真正对齐: 权重 INT4 + 激活 INT8 per-token)
    # - mxfp8:           MXFP8_DEFAULT_CFG  → w8a8_mxfp8 (MX 格式 8-bit 浮点)
    # - w4a8_mxfp4_mxfp8: W4A8_MXFP4_MXFP8_CFG → w4a8_mxfp4 (A5/A6 中间档: 权重 MXFP4 + 激活 MXFP8)
    # - w4a8_mxfp4_fp8:   W4A8_MXFP4_FP8_CFG → w4a8_mxfp4_fp8 (A5/A6: 权重 MXFP4 + 激活 FP8 E4M3
    #   per-tensor 静态, 上游 preset; 激活 FP8 伪量化走 fake_tensor_quant 的 fp8 cast 路径,
    #   已于 2026-12-08 四档空间实测通过 (校准/评分/量化/起服/评测全链路, ILP 选中 75 层))
    # 注意: INT8_PER_TOKEN_CFG / INT4_INT8_PER_TOKEN_CFG 为补充的 preset 常量,
    #       在 nvidia-modelopt 0.48.0 中通过新增 YAML preset + config.py 常量注册提供,
    #       保证 auto_quantize 的 recipe 字符串名为标准格式名, 与 MO_FORMAT_TO_EQUANT 映射对齐。
    #       W4A8_MXFP4_MXFP8_CFG 同理, 为自建 preset (modelopt_recipes/.../w4a8_mxfp4_mxfp8.yaml)。
    #       W4A8_MXFP4_FP8_CFG 为上游原生 preset (w4a8_mxfp4_fp8.yaml), 常量已预注册。
    QUANT_CFG = {
        "int8": mtq.INT8_DEFAULT_CFG,
        "int8_per_token": mtq.INT8_PER_TOKEN_CFG,
        "int4_int8_per_token": mtq.INT4_INT8_PER_TOKEN_CFG,
        "mxfp8": mtq.MXFP8_DEFAULT_CFG,
        # A5/A6 (950 系列) MXFP 原生格式
        "mxfp4": mtq.MXFP4_DEFAULT_CFG,
        # A5/A6 (950 系列) W4A8 MX 中间档 (权重 MXFP4 + 激活 MXFP8)
        "w4a8_mxfp4_mxfp8": mtq.W4A8_MXFP4_MXFP8_CFG,
        # A5/A6 (950 系列) W4A8 (权重 MXFP4 + 激活 FP8 per-tensor, 上游 preset)
        "w4a8_mxfp4_fp8": mtq.W4A8_MXFP4_FP8_CFG,
    }

    # 按 NPU 卡型号自动选择搜索空间（可通过 mo_search_space 手动覆盖）
    npu_type = mo_config.get("mo_npu_type", "")
    DEFAULT_SEARCH_SPACES = {
        # A2/A3 (910B/910C): INT8/INT4, 不含 MXFP8 (硬件无原生支持)
        "A2": "int8,int8_per_token,int4_int8_per_token",
        "A3": "int8,int8_per_token,int4_int8_per_token",
        # A5/A6 (950 系列): MXFP 原生支持（只做 MXFP 类型量化）
        # - mxfp4: MXFP4_DEFAULT_CFG → w4a4_mxfp4 (权4act4, 仅 950 系算子支持)
        # - w4a8_mxfp4_mxfp8: W4A8_MXFP4_MXFP8_CFG → w4a8_mxfp4 (权 MXFP4 + act MXFP8,
        #   与 w4a4 同为 effective-bits 4.0 的 "同成本、激活精度升级" 中间档)
        # - mxfp8: MXFP8_DEFAULT_CFG → w8a8_mxfp8
        # - w4a8_mxfp4_fp8: W4A8_MXFP4_FP8_CFG → w4a8_mxfp4_fp8
        "A5": "w4a8_mxfp4_mxfp8,w4a8_mxfp4_fp8,mxfp4,mxfp8",
        "A6": "w4a8_mxfp4_mxfp8,w4a8_mxfp4_fp8,mxfp4,mxfp8"
    }

    search_space = mo_config.get("mo_search_space", "")
    if not search_space:
        search_space = DEFAULT_SEARCH_SPACES.get(
            npu_type.upper(), "int8,int8_per_token,int4_int8_per_token"
        )
        logger.info(f"Auto-selected search space for NPU {npu_type}: {search_space}")
    quantization_formats = []
    for q in search_space.split(","):
        q = q.strip()
        if q in QUANT_CFG:
            quantization_formats.append(QUANT_CFG[q])
        else:
            logger.warning(
                f"Unknown or unsupported quantization format: '{q}', skipping. "
                f"Ascend NPU only supports: {list(QUANT_CFG.keys())}."
            )

    if not quantization_formats:
        logger.error("No valid quantization formats found in search_space.")
        return None

    # 配置 auto_quantize 参数
    mo_method = mo_config.get("mo_method", "aumann_shapley")
    effective_bits = float(mo_config.get("mo_effective_bits", 6.0))
    num_path_nodes = int(mo_config.get("mo_num_path_nodes", 2))

    # 构建 method 参数
    # MO 期望 dict 格式: {"method": "<name>", "<param>": <value>, ...}
    # 参考 model_quant.py:759: {"method": "aumann_shapley", "num_path_nodes": 2}
    if mo_method == "aumann_shapley":
        method_arg = {
            "method": "aumann_shapley",
            "num_path_nodes": num_path_nodes,
        }
    else:
        method_arg = mo_method

    # Checkpoint 路径：方案B 的关键
    # auto_quantize 的 checkpoint 参数：文件存在时恢复搜索状态（含敏感度分数），
    # 跳过昂贵的 score estimation 阶段，仅以新的 effective_bits 重新求解 ILP/LP。
    # 首次运行：checkpoint 不存在 → 执行完整敏感度分析 + 求解，结果写入 checkpoint。
    # 重求解（精度不达标）：checkpoint 存在 → 跳过敏感度分析，仅用新 effective_bits 重跑求解器。
    checkpoint_path = os.path.join(save_dir, "mo_auto_quantize_checkpoint.pt")
    if reuse_damage_model and os.path.exists(checkpoint_path):
        logger.info(
            f"Reusing MO search checkpoint: {checkpoint_path}\n"
            f"  Skipping sensitivity score estimation, re-solving with effective_bits={effective_bits}"
        )

    # 加载模型（即使 reuse 模式也需要加载模型，因为 auto_quantize 需要 model 实例）
    # 多卡时 device_map="auto" 自动分片；单卡时 device_map="npu:N" 精确指定
    # [NPU 适配] transformers >= 5.26 的 caching_allocator_warmup 在多卡 device_map=auto
    # 下会把接近整个模型的显存一次性预分配到单卡（实测 106G 模型时报 88G 单卡分配失败，
    # NPU 91.75G/卡）。warmup 仅是加载提速优化，跳过不影响正确性——此处 monkey-patch
    # 置空。仅在多卡 auto 分片时触发（单卡路径无此问题，无需 patch）。
    _skip_warmup = isinstance(device_map, str) and device_map == "auto"
    if _skip_warmup:
        try:
            import transformers.modeling_utils as _mu
            if hasattr(_mu, "caching_allocator_warmup"):
                _mu.caching_allocator_warmup = lambda *a, **k: None
                logger.info("Disabled transformers caching_allocator_warmup (multi-card NPU sharding).")
        except Exception as _e:
            logger.warning(f"warmup patch failed (non-fatal): {_e}")
    logger.info(f"Loading model from {model_path} (device_map={device_map})...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype="auto",
        device_map=device_map,
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token

    # 加载校准数据
    batch_size = int(mo_config.get("mo_batch_size", 1))
    calib_samples = int(mo_config.get("quant_samples_num", 128))

    data_loader = get_dataset_dataloader(
        dataset_name=calib_data_path,
        tokenizer=tokenizer,
        batch_size=batch_size,
        num_samples=calib_samples,
        device=device_str,
        # aumann_shapley 固定用 KL 散度对参考输出算损失，不使用 labels，
        # 关闭以跳过 HF 模型内部的 loss 计算（省一次交叉熵前向）。
        include_labels=False,
    )

    # 执行 auto_quantize
    # num_score_steps: aumann_shapley 的 score 估计步数。
    # 每步需 8 forward + 6 backward（3 格式 × 2 path_nodes + ref + corner），
    # 30B 模型单步约 11 分钟，全量 32 步需约 6 小时。
    # score 是跨样本累积的 KL 散度归因，8-16 步足够收敛。
    # 通过 config.yaml 的 aqt_mo_num_score_steps 配置；设为 0 则使用全部校准样本。
    mo_num_score_steps = int(mo_config.get("mo_num_score_steps", 0))
    if mo_num_score_steps > 0:
        num_score_steps = min(mo_num_score_steps, len(data_loader))
    else:
        num_score_steps = len(data_loader)
    logger.info(f"num_score_steps={num_score_steps} (mo_num_score_steps={mo_num_score_steps})")

    logger.info("Running mtq.auto_quantize...")

    # 修复 monkey-patch: modelopt 的 setup_model_for_gradient_checkpointing 会调用
    # model.gradient_checkpointing_enable({"use_reentrant": True})。
    # NPU 多卡 device_map="auto" 下 backward 时，跨卡 event handle 会被销毁
    # → rtStreamWaitEvent failed (EE1017)，无论 use_reentrant 是 True 还是 False。
    # 根因是 torch_npu 的多卡 backward 跨 stream 同步 bug，不是梯度检查点本身。
    # 解决方案：MO 敏感度分析改用单卡（57GB 模型装入单卡 65GB HBM），
    # 单卡 backward 不涉及跨卡 event handle，梯度检查点可正常使用。
    # 此处将 use_reentrant 改为 False（单卡下更安全，避免 reentrant 模式的已知问题）。
    _orig_gc_enable = type(model).gradient_checkpointing_enable

    def _patched_gc_enable(self, *args, **kwargs):
        logger.info("[fix] Forcing use_reentrant=False for gradient_checkpointing_enable")
        if args and isinstance(args[0], dict):
            args = ({"use_reentrant": False, **args[0]},) + args[1:]
        else:
            kwargs["use_reentrant"] = False
        return _orig_gc_enable(self, *args, **kwargs)

    type(model).gradient_checkpointing_enable = _patched_gc_enable

    # 修复 monkey-patch: checkpoint 反序列化会把 defaultdict(dict) 还原成普通 dict，
    # 导致 initialize_candidate_stats() 中 self.candidate_stats[name][...] 对新 key 抛 KeyError。
    # 在 load_search_checkpoint 后把 candidate_stats 转回 defaultdict(dict)。
    import modelopt.torch.opt.searcher as _searcher
    _orig_load = _searcher.BaseSearcher.load_search_checkpoint

    def _patched_load(self, strict=True):
        loaded = _orig_load(self, strict)
        if hasattr(self, "candidate_stats") and not isinstance(self.candidate_stats, defaultdict):
            logger.info("[fix] Restoring candidate_stats to defaultdict(dict) after checkpoint load")
            self.candidate_stats = defaultdict(dict, self.candidate_stats)
        return loaded

    _searcher.BaseSearcher.load_search_checkpoint = _patched_load

    # [NPU 适配] A5/A6 的 MXFP 搜索空间 (mxfp4/mxfp8) 在 eager 伪量化时调用
    # tensorrt::dynamic_block_quantize_op，该算子只有 CUDA 扩展实现 (modelopt_cuda_ext_mx)，
    # NPU 上会报 "Skipping extension modelopt_cuda_ext_mx because CUDA is not available"。
    # 这里为 NPU 后端注册纯 PyTorch 实现（语义对齐 CUDA kernel，注册前做逐位自检），
    # 必须在 import torch_npu 之后调用。INT8 搜索空间不经过该算子，注册无副作用。详见 mx_quant_npu.py。
    if device != "cpu":
        from .mx_quant_npu import register_npu_mx_dynamic_block_quantize

        register_npu_mx_dynamic_block_quantize()

    try:
        model, state_dict = mtq.auto_quantize(
            model,
            constraints={"effective_bits": effective_bits},
            data_loader=data_loader,
            forward_step=lambda m, b: m(**b).logits,
            # loss_func 被 aumann_shapley 忽略（固定用 KL 散度），不传以避免 warning
            quantization_formats=quantization_formats,
            num_calib_steps=len(data_loader),
            num_score_steps=num_score_steps,
            verbose=True,
            disabled_layers=disabled_layers or [],
            method=method_arg,
            checkpoint=checkpoint_path,
        )
    except Exception as e:
        logger.error(f"mtq.auto_quantize failed: {e}")
        logger.error(f"Traceback:\n{traceback.format_exc()}")
        return None

    # 打印量化摘要
    mtq.print_quant_summary(model)

    # 提取结果
    result = _extract_mo_results(state_dict, save_dir)

    # 保存完整 state_dict 供后续分析
    state_dict_path = os.path.join(save_dir, "mo_state_dict.json")
    _save_state_dict_summary(state_dict, state_dict_path)
    logger.info(f"Model Optimizer state_dict saved to {state_dict_path}")

    # 转换并保存 sensitivity_scores.json
    sensitivity_scores = result["sensitivity_scores"]
    os.makedirs(os.path.dirname(sensitivity_scores_save_path), exist_ok=True)
    with open(sensitivity_scores_save_path, "w") as f:
        json.dump(sensitivity_scores, f, indent=4)
    logger.info(f"Sensitivity scores saved to {sensitivity_scores_save_path}")

    # 保存 hybrid_quant_schema（首 trial 可直接使用）
    hybrid_quant_schema_path = os.path.join(save_dir, "mo_hybrid_quant_schema.json")
    with open(hybrid_quant_schema_path, "w") as f:
        json.dump(result["hybrid_quant_schema"], f, indent=4)
    logger.info(f"Hybrid quant schema saved to {hybrid_quant_schema_path}")

    # 保存 layer_configs（首 trial 的初始层配置状态）
    layer_configs_path = os.path.join(save_dir, "mo_layer_configs.json")
    with open(layer_configs_path, "w") as f:
        json.dump(result["layer_configs"], f, indent=4)
    logger.info(f"Layer configs saved to {layer_configs_path}")

    # 清理模型显存
    # MO 的 auto_quantize 会在 model 上插入 quantization observers/modules，
    # 且 state_dict/damage_model 可能持有对 model 子模块的引用。必须先 del 所有
    # 持有 model 引用的局部变量，再 gc + empty_cache，否则 HBM 不会真正释放。
    # 实测仅 del model 不够：方案B 重求解后 NPU 7 残留 ~30GB（模型分片的一半），
    # 导致下一 trial 的 vLLM 启动时 free memory 不足（需 48.77GB @ 0.8 util）。
    del model
    try:
        del state_dict
    except NameError:
        pass
    try:
        del data_loader
    except NameError:
        pass
    try:
        del tokenizer
    except NameError:
        pass

    gc.collect()
    if device != "cpu":
        # 同步所有 NPU 异步操作，确保引用的 tensor 真正释放后再 empty_cache
        torch.npu.synchronize()
        torch.npu.empty_cache()
        # 二次 gc：empty_cache 后可能触发 finalize 链，再回收一轮
        gc.collect()
        torch.npu.empty_cache()

        # 方案C：清理 vLLM/HCCL 可能残留的 /dev/shm 共享内存段。
        # Trial 2 (run002) 出现 "No available shared memory broadcast block found in 60s"
        # 和 "4 leaked shared_memory objects to clean up at shutdown"，根因怀疑是 MO
        # 分析在主进程内加载模型后，HCCL/NPU 通信层在 /dev/shm 残留共享内存段，
        # 导致下一 trial 的 vLLM EngineCore 无法获取共享内存广播块 → graph replay hang。
        # MO 分析用 NPU 6,7，vLLM 评测也用 6,7，共享内存命名空间冲突。
        try:
            import glob as _glob_shm
            cleaned_shm = []
            for _shm_path in _glob_shm.glob("/dev/shm/vllm*"):
                try:
                    os.remove(_shm_path)
                    cleaned_shm.append(_shm_path)
                except OSError:
                    pass
            # 同时清理可能的 HCCL/PyTorch 共享内存段
            for _shm_path in _glob_shm.glob("/dev/shm/nccl-*"):
                try:
                    os.remove(_shm_path)
                    cleaned_shm.append(_shm_path)
                except OSError:
                    pass
            for _shm_path in _glob_shm.glob("/dev/shm/torch_*"):
                try:
                    os.remove(_shm_path)
                    cleaned_shm.append(_shm_path)
                except OSError:
                    pass
            if cleaned_shm:
                logger.info(
                    f"Cleaned {len(cleaned_shm)}残留共享内存段: {cleaned_shm[:5]}..."
                )
        except Exception as _exc_shm:
            logger.warning(f"Shared memory cleanup failed (non-fatal): {_exc_shm}")

    return result


def _extract_mo_results(
    state_dict: Dict[str, Any], save_dir: str
) -> Dict[str, Any]:
    """从 auto_quantize 的 state_dict 中提取 EquiQuant 需要的信息。

    Args:
        state_dict: mtq.auto_quantize 返回的 state_dict
        save_dir: 结果保存目录

    Returns:
        包含以下键的字典:
        - sensitivity_scores: EquiQuant 格式的敏感度分数 {layer_name: {score4, score8, size}}
        - hybrid_quant_schema: EquiQuant 格式的混合量化配置
        - layer_configs: EquiQuant 格式的层配置状态
        - mo_recipe: 原始 Model Optimizer recipe（供调试）
    """
    best_recipe = state_dict.get("best", {}).get("recipe", {})
    candidate_stats = state_dict.get("candidate_stats", {})
    damage_model = state_dict.get("damage_model", {})

    # 1. 提取 per-group 的归因分数
    # as_scores: {format_label: {group_name: float}}
    as_scores = {}
    b_scores = {}
    if damage_model and isinstance(damage_model, dict):
        as_scores = damage_model.get("as_scores", {})
        b_scores = damage_model.get("b", {})

    # 2. 构建 per-module 的格式选择映射
    # module_name → equant_format
    module_format_map: Dict[str, str] = {}
    module_group_map: Dict[str, str] = {}  # module_name → group_name (hparam_name)

    for hparam_name, recipe in best_recipe.items():
        module_name = _extract_module_name(hparam_name)
        recipe_str = str(recipe)
        equant_format = _map_format_to_equant(recipe_str)
        module_format_map[module_name] = equant_format
        module_group_map[module_name] = hparam_name

        # 如果有候选统计信息，获取该组包含的所有模块名
        if hparam_name in candidate_stats:
            stat = candidate_stats[hparam_name]
            group_modules = stat.get("module_names", [module_name])
            for mod_name in group_modules:
                module_format_map[mod_name] = equant_format
                module_group_map[mod_name] = hparam_name

    logger.info(f"Extracted format mapping for {len(module_format_map)} modules")

    # 3. 构建 EquiQuant 格式的 sensitivity_scores
    # 按层分组（与 compute_sensitivity_scores.py 的输出格式一致）
    sensitivity_scores: Dict[str, Dict[str, Any]] = {}

    # 收集所有唯一的层分组名
    layer_groups_seen: Dict[str, list] = {}  # group_name → [module_names]
    for module_name, equant_format in module_format_map.items():
        group_name = _get_layer_group_name(module_name)
        if group_name not in layer_groups_seen:
            layer_groups_seen[group_name] = []
        layer_groups_seen[group_name].append(module_name)

    # 为每个层分组计算 score4/score8
    for group_name, modules in layer_groups_seen.items():
        # 取该组第一个模块的格式作为代表
        primary_module = modules[0]
        equant_format = module_format_map.get(primary_module, "w8a8_dynamic")
        hparam_name = module_group_map.get(primary_module)

        # 获取归因分数
        as_score = 0.0
        if as_scores and hparam_name:
            # 在 as_scores 中查找该组的归因分数
            # as_scores 的 key 是 format_label，value 是 {group_name: float}
            # group_name 在 as_scores 中可能就是 hparam_name 或其简化形式
            for fmt_label, group_scores in as_scores.items():
                # 尝试匹配 hparam_name 或 module_name
                for gname, score in group_scores.items():
                    if hparam_name in gname or gname in hparam_name:
                        as_score = max(as_score, abs(score))
                        break

        # 估算 score4/score8
        score4, score8 = _compute_mock_score4_score8(
            _format_to_mo_label(equant_format), as_score
        )

        # 估算 size（粗略估计，权重参数量 × 位数）
        # 实际 size 在 EquiQuant 中用于 budget 计算，当前 budget 已废弃
        # 这里给一个合理的默认值
        size_4bit = 1.0  # MB (占位)
        size_8bit = 2.0  # MB (占位)
        size_float = 4.0  # MB (占位)

        if equant_format == "float":
            size = size_float
        elif equant_format == "w4a8_dynamic":
            size = size_4bit
        elif equant_format == "w4a4_mxfp4":
            size = size_4bit  # MXFP4 权重同为 4-bit
        elif equant_format == "w4a8_mxfp4":
            size = size_4bit  # W4A8 MX: MXFP4 权重同为 4-bit (与 w4a4 同成本)
        elif equant_format == "w4a8_mxfp4_fp8":
            size = size_4bit  # W4A8 MXFP4+FP8: 权重同为 MXFP4 4-bit (与 w4a4 同成本)
        elif equant_format == "w8a8_mxfp8":
            size = size_8bit  # MXFP8 同为 8-bit
        else:
            size = size_8bit

        sensitivity_scores[group_name] = {
            "size": size,
            "score4": score4,
            "score8": score8,
        }

    logger.info(f"Built sensitivity_scores for {len(sensitivity_scores)} layer groups")

    # 4. 构建 hybrid_quant_schema（EquiQuant 格式）
    # 格式: {"w4a8_dynamic": {"include": [...], "exclude": [...]}, ...}
    schema: Dict[str, Dict[str, list]] = {
        "w4a8_dynamic": {"include": [], "exclude": []},
        "w8a8_default": {"include": [], "exclude": []},
        "w8a8_dynamic": {"include": [], "exclude": []},
        "w8a8_mxfp8": {"include": [], "exclude": []},
        "w4a4_mxfp4": {"include": [], "exclude": []},
        # W4A8 MX 中间档 (权重 MXFP4 + 激活 MXFP8): 落地为 msmodelslim W4A8_MXFP，
        # 推理路径已于 2026-12-08 实测通过。
        "w4a8_mxfp4": {"include": [], "exclude": []},
        # W4A8 MXFP4 + FP8 per-tensor 静态激活: 落地时并入 w4a8_mxfp4
        # (见 quantizer.py: 两者同为 4-bit 权重 + 8-bit 浮点激活)。
        "w4a8_mxfp4_fp8": {"include": [], "exclude": []},
    }

    for module_name, equant_format in module_format_map.items():
        if equant_format in schema:
            schema[equant_format]["include"].append(f"*{module_name}*")
        elif equant_format == "float":
            # float 层不需要在 schema 中显式列出
            pass

    # 5. 构建 layer_configs（EquiQuant 格式）
    # 格式: {layer_name: {"weight_bits": int, "act_scope": str}}
    layer_configs: Dict[str, Dict[str, Any]] = {}
    for group_name, modules in layer_groups_seen.items():
        primary_module = modules[0]
        equant_format = module_format_map.get(primary_module, "w8a8_dynamic")

        if equant_format == "float":
            weight_bits = 16
            act_scope = "per_token"
        elif equant_format == "w4a8_dynamic":
            weight_bits = 4
            act_scope = "per_token"
        elif equant_format == "w8a8_default":
            weight_bits = 8
            act_scope = "per_tensor"
        elif equant_format == "w8a8_mxfp8":
            weight_bits = 8
            act_scope = "mxfp8"
        elif equant_format == "w4a4_mxfp4":
            weight_bits = 4
            act_scope = "mxfp4"
        elif equant_format == "w4a8_mxfp4":
            weight_bits = 4
            act_scope = "mxfp8"
        elif equant_format == "w4a8_mxfp4_fp8":
            weight_bits = 4
            act_scope = "fp8"
        else:  # w8a8_dynamic
            weight_bits = 8
            act_scope = "per_token"

        layer_configs[group_name] = {
            "weight_bits": weight_bits,
            "act_scope": act_scope,
        }

    logger.info(f"Built layer_configs for {len(layer_configs)} layer groups")

    # 6. 提取 predicted_damage（如果有）
    predicted_damage = state_dict.get("best", {}).get("predicted_damage")
    predicted_damage_valid = state_dict.get("best", {}).get("predicted_damage_valid")
    if predicted_damage is not None:
        logger.info(
            f"Model Optimizer predicted_damage: {predicted_damage:.6f} nats "
            f"(valid={predicted_damage_valid})"
        )

    # 7. 提取 completeness 诊断
    if damage_model and isinstance(damage_model, dict):
        completeness = damage_model.get("completeness")
        dm_valid = damage_model.get("valid")
        approx_flags = damage_model.get("approximation_flags", [])
        if completeness is not None:
            logger.info(f"Aumann-Shapley completeness: {completeness:.4f} (valid={dm_valid})")
        if approx_flags:
            logger.warning(f"Approximation flags: {approx_flags}")

    return {
        "sensitivity_scores": sensitivity_scores,
        "hybrid_quant_schema": schema,
        "layer_configs": layer_configs,
        "mo_recipe": {
            str(k): str(v) for k, v in best_recipe.items()
        },
    }


def _format_to_mo_label(equant_format: str) -> str:
    """将 EquiQuant 格式名反映射为 Model Optimizer 格式标签（用于 score 估算）。"""
    reverse_map = {v: k for k, v in MO_FORMAT_TO_EQUANT.items()}
    return reverse_map.get(equant_format, "INT8_DEFAULT_CFG")


def _save_state_dict_summary(state_dict: Dict[str, Any], path: str) -> None:
    """保存 state_dict 的可序列化摘要（去除不可序列化的对象）。"""
    summary = {}

    # best recipe
    best = state_dict.get("best", {})
    summary["best"] = {
        "recipe": {str(k): str(v) for k, v in best.get("recipe", {}).items()},
        "constraints": best.get("constraints", {}),
        "score": best.get("score"),
        "is_satisfied": best.get("is_satisfied"),
        "predicted_damage": best.get("predicted_damage"),
        "predicted_damage_valid": best.get("predicted_damage_valid"),
    }

    # damage model 摘要
    dm = state_dict.get("damage_model")
    if dm and isinstance(dm, dict):
        summary["damage_model"] = {
            "link": dm.get("link"),
            "f_corner": dm.get("f_corner"),
            "c": dm.get("c"),
            "kappa": dm.get("kappa"),
            "completeness": dm.get("completeness"),
            "valid": dm.get("valid"),
            "approximation_flags": dm.get("approximation_flags", []),
        }

    # candidate_stats 摘要
    cs = state_dict.get("candidate_stats", {})
    summary["candidate_stats_summary"] = {}
    for name, stat in cs.items():
        summary["candidate_stats_summary"][name] = {
            "formats": [str(f) for f in stat.get("formats", [])],
            "scores": stat.get("scores", []),
            "raw_scores": stat.get("raw_scores", []),
            "costs": stat.get("costs", []),
            "module_names": stat.get("module_names", []),
        }

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(summary, f, indent=4, default=str)
