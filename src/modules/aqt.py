import json
import os
import shlex

from ..utils.logger import logger
from ..utils.shell import ShellRunner
from ..utils.paths import (
    DEFAULT_AQT_RESULTS_DIR_NAME,
    ENV_AQT_RESULTS_DIR,
    ORIGINAL_BASE_DIR_NAME,
    normalize_path,
    resolve_workspace_dir,
)


# 支持的敏感度分析方法
SUPPORTED_SENSITIVITY_METHODS = ["mse", "aumann_shapley"]


class AutomaticQuantizationTool:
    """
    封装 AQT 的两步调用：
    1) 计算敏感度，生成 sensitivity_scores.json
    2) 基于模板 + 敏感度，输出最终的 hybrid_quant_schema

    支持两种敏感度分析方法：
    - "mse": EquiQuant 原生零阶方法（逐层 fake-quant + MSE/Cosine/KL）
    - "aumann_shapley": Model Optimizer 路径积分 KL 损伤归因方法
    """

    def __init__(
        self,
        aqt_config: dict,
        tuning_strategy: dict,
        base_model_path: str,
        workspace: dict,
        quant_type: str = "minmax",
    ):
        self.config = aqt_config or {}
        self.tuning_strategy = tuning_strategy or {}
        self.base_model_path = os.path.abspath(base_model_path)
        self.workspace = workspace or {}
        self.quant_type = quant_type

        self.metric = self.config.get("sensitivity_metric", "mse")
        self.sensitivity_method = self.config.get("sensitivity_method", "mse")
        if self.sensitivity_method not in SUPPORTED_SENSITIVITY_METHODS:
            raise ValueError(
                f"`sensitivity_method` must be one of {SUPPORTED_SENSITIVITY_METHODS}, "
                f"but got '{self.sensitivity_method}'"
            )
        logger.info(f"AQT sensitivity method: {self.sensitivity_method}")

        # 先取环境变量 EQ_AQT_RESULTS_DIR，再取配置里的 results_dir（GlobalConfig 已解析成绝对路径），
        # 最后按工作区根目录下的 aqt_results。
        self.results_root = resolve_workspace_dir(
            self.config.get("results_dir"),
            ENV_AQT_RESULTS_DIR,
            DEFAULT_AQT_RESULTS_DIR_NAME,
            normalize_path(self.workspace.get("base_dir") or ORIGINAL_BASE_DIR_NAME),
            "aqt_results_dir",
        )
        self.omp_num_threads = int(self.config.get("omp_num_threads", 32))
        self.visible_devices = str(self.config.get("ascend_visible_devices", "0"))

        self.layer_configs_path = os.path.join(self.results_root, "layer_configs.json")
        self.initial_configs_rules_path = os.path.join(self.results_root, "initial_configs_rules.json")
        self.sensitivity_scores_save_path = os.path.join(
            self.results_root, self.quant_type, "sensitivity_scores.json"
        )
        self.priority_queue = []

        # Model Optimizer 方法的输出路径
        self.mo_hybrid_quant_schema_path = os.path.join(
            self.results_root, self.quant_type, "mo_hybrid_quant_schema.json"
        )
        self.mo_layer_configs_path = os.path.join(
            self.results_root, self.quant_type, "mo_layer_configs.json"
        )

        # Save rules to JSON for launch.py
        os.makedirs(self.results_root, exist_ok=True)
        with open(self.initial_configs_rules_path, "w") as f:
            json.dump(self.tuning_strategy.get("initial_layer_configs", []), f, indent=4)

    def get_priority_queue(self):
        """
        Calculates all possible upgrades for all layers based on custom upgrade_schemes 
        and sorts them by efficiency value.
        """
        if self.priority_queue:
            return self.priority_queue

        if not os.path.exists(self.sensitivity_scores_save_path):
            logger.error("Sensitivity scores not found. Call compute_sensitivity_scores_only first.")
            return []

        with open(self.sensitivity_scores_save_path, 'r') as f:
            scores = json.load(f)

        import re
        upgrade_rules = self.tuning_strategy.get("upgrade_schemes", [])
        
        # Default path if no rule matches
        default_path = ["w4a8_dynamic", "w8a8_default", "w8a8_dynamic", "w8a8_mxfp8", "w4a4_mxfp4", "float"]

        upgrades = []
        for name, data in scores.items():
            # 1. Determine upgrade path for this layer
            path = default_path
            for rule in upgrade_rules:
                reg = rule.get("regex")
                if reg and re.match(reg, name):
                    path = rule.get("path", default_path)
                    break
            
            # 2. Generate transitions (Phase = index in path)
            for i in range(len(path) - 1):
                source = path[i]
                target = path[i+1]
                phase = i + 1
                
                # Skip invalid source configs for simulation
                if source not in ["w4a8_dynamic", "w8a8_default", "w8a8_dynamic", "w8a8_mxfp8", "w4a4_mxfp4"]:
                    continue
                
                val = self._calculate_transition_value(data, source, target)
                
                # Determine size increment for apply_upgrades logic if needed
                # (Though apply_upgrades currently doesn't use size_inc, only phase)
                upgrades.append({
                    "layer": name,
                    "target": target,
                    "source": source, # Helpful for validation
                    "val": val,
                    "phase": phase
                })

        # Phase ASC, score DESC
        self.priority_queue = sorted(upgrades, key=lambda x: (x['phase'], -x['val']))
        return self.priority_queue

    def _calculate_transition_value(self, data, source, target):
        """
        Helper to calculate accuracy gain for a transition.
        Now uses absolute metric reduction (e.g. MSE, Cosine) instead of size-normalized efficiency.
        """
        # score4 and score8 are now raw metric values from compute_sensitivity_scores.py
        val4 = data.get("score4", 0)
        val8 = data.get("score8", 0)
        val_f = 0.0
        
        # Helper to get Metric for a config name
        def get_val(cfg):
            if cfg == "w4a8_dynamic": return val4
            if cfg in ["w8a8_default", "w8a8_dynamic"]: return val8
            return val_f

        m_src = get_val(source)
        m_tgt = get_val(target)
        
        # Absolute Metric Reduction
        diff_metric = max(m_src - m_tgt, 0)
        
        # Special case: w8_default -> w8_dynamic / w8_mxfp8 (No weight metric change)
        # We still want to prioritize fixing sensitive layers first in Phase 1.
        if source == "w8a8_default" and target in ("w8a8_dynamic", "w8a8_mxfp8"):
            return val8 # Higher metric value means more sensitive
        # Special case: -> w4a4_mxfp4 (MXFP 4-bit, A5/A6 only): same weight-bit metric as score4
        if target == "w4a4_mxfp4":
            return val4
            
        return diff_metric

    def apply_upgrades(self, k: int):
        """
        Applies the next k valid upgrades from the priority queue to the current layer_configs state.
        Respects strict phasing: only upgrades from the lowest active phase are applied.
        """
        if not os.path.exists(self.layer_configs_path):
            logger.warning("No layer_configs.json found. Initial heuristic will be used in launch.py")
            return

        with open(self.layer_configs_path, 'r') as f:
            current_state = json.load(f)

        pq = self.get_priority_queue()

        # 1. Identify valid upgrades and the current active phase
        valid_upgrades = []
        active_phase = 99

        for upgrade in pq:
            layer = upgrade["layer"]
            target = upgrade["target"]
            source = upgrade["source"]
            phase = upgrade["phase"]

            if layer not in current_state:
                continue
            curr = current_state[layer]
            
            # Map current state bits/scope to config names for comparison
            curr_cfg_name = "float"
            if curr["weight_bits"] == 4:
                if curr["act_scope"] == "per_token":
                    curr_cfg_name = "w4a8_dynamic"
                elif curr["act_scope"] == "mxfp4":
                    curr_cfg_name = "w4a4_mxfp4"
                elif curr["act_scope"] == "mxfp8":
                    curr_cfg_name = "w4a8_mxfp4"
                elif curr["act_scope"] == "fp8":
                    curr_cfg_name = "w4a8_mxfp4_fp8"
                else:
                    curr_cfg_name = "w4a8_dynamic"
            elif curr["weight_bits"] == 8:
                if curr["act_scope"] == "per_token":
                    curr_cfg_name = "w8a8_dynamic"
                elif curr["act_scope"] == "per_tensor":
                    curr_cfg_name = "w8a8_default"
                elif curr["act_scope"] == "mxfp8":
                    curr_cfg_name = "w8a8_mxfp8"
                elif curr["act_scope"] == "mxfp4":
                    curr_cfg_name = "w4a4_mxfp4"

            # A transition is valid if the source matches current state
            if source == curr_cfg_name:
                valid_upgrades.append(upgrade)
                active_phase = min(active_phase, phase)

        if not valid_upgrades:
            logger.info("No more valid upgrades available in priority queue.")
            return

        # 2. Filter upgrades to only those in the current active phase
        target_pool = [u for u in valid_upgrades if u["phase"] == active_phase]
        logger.info(f"Tuning Phase {active_phase}: {len(target_pool)} potential upgrades remaining.")

        # 3. Apply top k upgrades from the target pool
        upgraded_count = 0
        for upgrade in target_pool:
            if upgraded_count >= k:
                break

            layer = upgrade["layer"]
            target = upgrade["target"]
            curr = current_state[layer]

            if target == "float":
                curr["weight_bits"] = 16
            elif target == "w8a8_default":
                curr["weight_bits"] = 8
                curr["act_scope"] = "per_tensor"
            elif target == "w8a8_dynamic":
                curr["weight_bits"] = 8
                curr["act_scope"] = "per_token"
            elif target == "w8a8_mxfp8":
                curr["weight_bits"] = 8
                curr["act_scope"] = "mxfp8"
            elif target == "w4a8_dynamic":
                curr["weight_bits"] = 4
                curr["act_scope"] = "per_token"
            elif target == "w4a4_mxfp4":
                curr["weight_bits"] = 4
                curr["act_scope"] = "mxfp4"
            elif target == "w4a8_mxfp4":
                # W4A8 MX 中间档: 权重 MXFP4 + 激活 MXFP8
                curr["weight_bits"] = 4
                curr["act_scope"] = "mxfp8"
            elif target == "w4a8_mxfp4_fp8":
                # W4A8: 权重 MXFP4 + 激活 FP8 per-tensor
                curr["weight_bits"] = 4
                curr["act_scope"] = "fp8"

            logger.info(f"Applying Upgrade (Phase {active_phase}): {layer} -> {target}")
            upgraded_count += 1

        with open(self.layer_configs_path, 'w') as f:
            json.dump(current_state, f, indent=4)

        logger.info(f"Applied {upgraded_count} upgrades to state in Phase {active_phase}.")
    # ------------------------------------------------------------------ #
    # AQT 执行
    # ------------------------------------------------------------------ #
    def _compute_sensitivity_scores_cmd(
        self,
        save_dir: str,
        quant_data_path: str,
        quant_data_save_path: str,
    ) -> str:
        cmd = (
            f"export ASCEND_RT_VISIBLE_DEVICES={shlex.quote(self.visible_devices)}; "
            f"export OMP_NUM_THREADS={self.omp_num_threads}; "
            f"python -m src.aqt.compute_sensitivity_scores "
            f"--model-name-or-path {shlex.quote(self.base_model_path)} "
            f"--seed 42 "
            f"--quant-data-path {shlex.quote(quant_data_path)} "
            f"--quant-data-save-path {shlex.quote(quant_data_save_path)} "
            f"--quant-samples-num {self.config.get('quant_samples_num', 128)} "
            f"--quant-context-length {self.config.get('quant_context_length', 4096)} "
            f"--quant-type {self.quant_type} "
            f"--sensitivity-metric {shlex.quote(self.metric)} "
            f"--save-dir {shlex.quote(save_dir)} "
            f"--sensitivity_scores_save_path {shlex.quote(self.sensitivity_scores_save_path)} "
        )
        if self.config.get('is_mm', False):
            cmd += "--is-mm "
        if self.config.get('is_deepseek_v32', False):
            cmd += "--is-deepseek-v32 "
        return cmd

    def compute_sensitivity_scores_only(self, flag: bool = True):
        """执行敏感度分析，根据配置的方法分发到对应的实现。

        Args:
            flag: True 执行分析，False 跳过
        """
        if not flag:
            logger.info("Sensitivity analysis skipped!")
            return

        if self.sensitivity_method == "aumann_shapley":
            self._compute_mo_sensitivity()
        else:
            self._compute_mse_sensitivity()

    def import_mo_layer_configs(self):
        """将 MO 产物 mo_layer_configs.json 复制到 AQT 的 layer_configs.json。

        根治场景：sensitivity_scores.json 已存在时 engine 会跳过分析（Step 0 的
        "Sensitivity scores already exist" 分支），从而连带跳过 _run_mo_analysis
        里的复制步骤。典型触发路径：手动用子进程入口 run_mo_sensitivity 先跑了
        分析（产物落在 aqt_results/<quant_type>/），随后启动 main.py 时按"跳过
        分析"衔接——MO 的最优 layer_configs 不会被搬运，首 trial 退化为
        launch.py 启发式。此方法幂等：MO 产物存在且目标缺失/不一致时搬运。
        """
        if not os.path.exists(self.mo_layer_configs_path):
            logger.warning(
                f"MO layer_configs not found at {self.mo_layer_configs_path}. "
                "First trial will use launch.py heuristic."
            )
            return False
        if os.path.exists(self.layer_configs_path):
            try:
                with open(self.layer_configs_path, "r") as f:
                    current = json.load(f)
                with open(self.mo_layer_configs_path, "r") as f:
                    mo_cfg = json.load(f)
                if current == mo_cfg:
                    return True
            except Exception:
                pass  # 读不了就覆盖，下面统一搬运
        import shutil
        os.makedirs(os.path.dirname(self.layer_configs_path), exist_ok=True)
        shutil.copy2(self.mo_layer_configs_path, self.layer_configs_path)
        logger.info(
            f"Copied MO layer_configs to {self.layer_configs_path} "
            "(first trial will use MO optimal config directly)"
        )
        return True

    def _compute_mse_sensitivity(self):
        """EquiQuant 原生零阶敏感度分析（MSE/Cosine/KL）。"""
        save_dir = os.path.join(self.results_root, self.quant_type)
        os.makedirs(save_dir, exist_ok=True)

        quant_data_path = self.config.get("quant_data_path")
        if not quant_data_path:
            logger.error("AQT requires `aqt_quant_data_path` in config.")
            return None
        quant_data_path = os.path.abspath(quant_data_path)
        quant_data_save_path = os.path.join(self.results_root, "calib_data.pt")
        os.makedirs(os.path.dirname(quant_data_save_path), exist_ok=True)

        compute_sensitivity_scores_cmd = self._compute_sensitivity_scores_cmd(
            save_dir, quant_data_path, quant_data_save_path
        )
        success, stdout, stderr = ShellRunner.run_cmd(
            compute_sensitivity_scores_cmd,
            timeout=10800,
            log_path=os.path.join(self.results_root, "compute_sensitivity_scores.log")
        )
        if not success or not os.path.exists(self.sensitivity_scores_save_path):
            logger.error("Computing sensitivity scores (mse) failed.")

    def _compute_mo_sensitivity(self):
        """Model Optimizer Aumann-Shapley 敏感度分析（首次运行，完整分析）。"""
        return self._run_mo_analysis(reuse_damage_model=False)

    def resolve_with_higher_budget(self):
        """方案B：精度不达标时，调大 effective_bits 重新调用 MO 求解。

        利用 auto_quantize 的 checkpoint 机制，复用首次运行已计算的敏感度分数
        （跳过前向+反向的 score estimation 阶段），仅以更大的 effective_bits
        重新求解 ILP/LP，得到更宽松的混合精度配置。

        每次调用将 effective_bits 增加 `effective_bits_step`，
        直到达到 `effective_bits_max` 或精度达标。
        """
        current_bits = float(self.config.get("mo_effective_bits", 6.0))
        step = float(self.config.get("mo_effective_bits_step", 0.5))
        max_bits = float(self.config.get("mo_effective_bits_max", 16.0))

        new_bits = current_bits + step
        if new_bits > max_bits:
            logger.warning(
                f"effective_bits已达上限 {max_bits}（当前 {current_bits}），无法继续增大。"
            )
            return False

        logger.info(
            f"方案B 重求解：effective_bits {current_bits} → {new_bits} "
            f"(step={step}, max={max_bits})"
        )
        self.config["mo_effective_bits"] = new_bits

        result = self._run_mo_analysis(reuse_damage_model=True)
        if result is None:
            logger.error("MO 重求解失败。")
            return False

        return True

    def re_solve_with_current_budget(self):
        """以 config 当前的 effective_bits 复用 checkpoint 重求解 ILP/LP。

        与 resolve_with_higher_budget（方案B，自动 +step）不同：本方法用于
        冷启动场景——sensitivity_scores/checkpoint 已存在但求解产物被清
        （例如用户改了 effective_bits 重新开始），按当前 config 的预算
        直接重解，不自动加步长。
        """
        result = self._run_mo_analysis(reuse_damage_model=True)
        if result is None:
            logger.error("MO re-solve (current budget) failed.")
            return False
        return True

    def _run_mo_analysis(self, reuse_damage_model: bool):
        """执行 MO 敏感度分析（首次或重求解），在独立子进程中运行。

        子进程隔离：MO 的 auto_quantize 会加载 57GB 模型到 NPU 并初始化 HCCL，
        即使分析后 del model + gc + empty_cache，NPU 驱动层/HCCL 仍有残留状态，
        导致主进程后续启动的 vLLM graph replay hang（31 分钟后 NPU error 507011）。
        将 MO 分析放到子进程中，子进程退出后 NPU 资源由操作系统彻底回收，
        主进程的 NPU context 从未被 MO 初始化，彻底避免污染。

        Args:
            reuse_damage_model: False=首次完整分析；True=复用 checkpoint 重求解
        """
        save_dir = os.path.join(self.results_root, self.quant_type)
        os.makedirs(save_dir, exist_ok=True)

        quant_data_path = self.config.get("quant_data_path")
        if not quant_data_path:
            logger.error("AQT requires `aqt_quant_data_path` in config.")
            return None
        quant_data_path = os.path.abspath(quant_data_path)

        # 获取 disabled_layers（从 tuning_strategy 或 config 中）
        disabled_layers = self.config.get("disabled_layers", [])

        if reuse_damage_model:
            logger.info("MO re-solve (方案B): reusing cached sensitivity scores...")
        else:
            logger.info("Running Model Optimizer sensitivity analysis (aumann_shapley)...")

        # --- 子进程隔离：参照 MSE 的 _compute_sensitivity_scores_cmd 模式 ---
        # 1. 将 mo_config 和 disabled_layers 写入临时 JSON 文件
        import tempfile
        mo_config_json_path = os.path.join(save_dir, ".mo_config_tmp.json")
        with open(mo_config_json_path, "w") as f:
            # self.config 可能包含不可序列化的对象，只保存 MO 需要的字段
            mo_config_subset = {}
            for key in list(self.config.keys()):
                val = self.config[key]
                if isinstance(val, (str, int, float, bool, list, dict, type(None))):
                    mo_config_subset[key] = val
            json.dump(mo_config_subset, f, default=str)

        disabled_layers_json_path = os.path.join(save_dir, ".disabled_layers_tmp.json")
        with open(disabled_layers_json_path, "w") as f:
            json.dump(disabled_layers, f)

        result_json_path = os.path.join(save_dir, ".mo_result_tmp.json")

        # 2. 构建子进程命令
        # MO 分析用的 NPU 卡由 config 中 mo_visible_devices 指定（如 "6,7"），
        # 不能用 self.visible_devices（量化用卡 2,3），否则 MO 会占用错误的卡。
        mo_visible_devices = str(self.config.get("mo_visible_devices", self.visible_devices))
        mo_omp_threads = str(self.config.get("mo_omp_num_threads", "32"))

        cmd = (
            f"export ASCEND_RT_VISIBLE_DEVICES={shlex.quote(mo_visible_devices)}; "
            f"export OMP_NUM_THREADS={shlex.quote(mo_omp_threads)}; "
            f"python -m src.aqt.run_mo_sensitivity "
            f"--model-path {shlex.quote(self.base_model_path)} "
            f"--calib-data-path {shlex.quote(quant_data_path)} "
            f"--save-dir {shlex.quote(save_dir)} "
            f"--sensitivity-scores-save-path {shlex.quote(self.sensitivity_scores_save_path)} "
            f"--mo-config-json {shlex.quote(mo_config_json_path)} "
            f"--disabled-layers-json {shlex.quote(disabled_layers_json_path)} "
        )
        if reuse_damage_model:
            cmd += "--reuse-damage-model "
        cmd += f"--result-json {shlex.quote(result_json_path)}"

        # 3. 在子进程中执行 MO 分析
        mo_log_path = os.path.join(self.results_root, "mo_sensitivity_subprocess.log")
        success, stdout, stderr = ShellRunner.run_cmd(
            cmd,
            timeout=10800,  # 3 小时（首次分析可能很慢）
            log_path=mo_log_path,
        )

        # 清理临时 JSON 文件
        for tmp_path in [mo_config_json_path, disabled_layers_json_path]:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

        if not success or not os.path.exists(result_json_path):
            logger.error(
                f"MO sensitivity analysis subprocess failed. "
                f"See log: {mo_log_path}"
            )
            return None

        # 4. 读取子进程结果
        with open(result_json_path, "r") as f:
            result_summary = json.load(f)

        # 清理结果临时文件
        try:
            os.remove(result_json_path)
        except OSError:
            pass

        if result_summary.get("status") != "ok":
            logger.error("MO sensitivity analysis subprocess returned failure status.")
            return None

        logger.info("MO sensitivity analysis subprocess completed successfully.")

        # 5. 子进程已将完整结果保存到 save_dir 下的文件中。
        # 主进程不持有 MO 的 Python 对象（这正是子进程隔离的关键），
        # 只需检查关键输出文件是否存在，并复制 layer_configs。
        result = {
            "save_dir": save_dir,
            "sensitivity_scores_save_path": self.sensitivity_scores_save_path,
        }

        # 将 MO 生成的 layer_configs 复制到 AQT 的 layer_configs_path
        # 这样首 trial 会直接使用 MO 的最优配置，而无需走 launch.py 的启发式决策
        if os.path.exists(self.mo_layer_configs_path):
            import shutil
            shutil.copy2(self.mo_layer_configs_path, self.layer_configs_path)
            logger.info(
                f"Copied MO layer_configs to {self.layer_configs_path} "
                f"(first trial will use MO optimal config directly)"
            )

        return result

    def _run_cmd(
        self,
        hybrid_quant_schema_path: str,
        hybrid_quant_schema_re_path: str,
    ) -> str:
        cmd = (
            f"export ASCEND_RT_VISIBLE_DEVICES={shlex.quote(self.visible_devices)}; "
            f"export OMP_NUM_THREADS={self.omp_num_threads}; "
            f"python -m src.aqt.launch "
            f"--model-name-or-path {shlex.quote(self.base_model_path)} "
            f"--layer-configs-path {shlex.quote(self.layer_configs_path)} "
            f"--initial-configs-rules-path {shlex.quote(self.initial_configs_rules_path)} "
            f"--hybrid-quant-schema-path {shlex.quote(hybrid_quant_schema_path)} "
            f"--hybrid-quant-schema-re-path {shlex.quote(hybrid_quant_schema_re_path)} "
            f"--sensitivity-scores-save-path {shlex.quote(self.sensitivity_scores_save_path)} "
        )
        if self.config.get('is_mm', False):
            cmd += "--is-mm "
        return cmd

    def run(
        self, run_id: int) -> str:
        """
        运行 AQT 获取敏感度分析得到的量化配置。
        """
        save_dir = os.path.join(self.results_root, f"run{run_id:03d}")
        os.makedirs(save_dir, exist_ok=True)
        hybrid_quant_schema_path = os.path.join(save_dir, "hybrid_quant_schema.json")
        hybrid_quant_schema_re_path = os.path.join(
            save_dir, "hybrid_quant_schema_re.json"
        )

        run_cmd = self._run_cmd(
            hybrid_quant_schema_path,
            hybrid_quant_schema_re_path,
        )
        success, stdout, stderr = ShellRunner.run_cmd(
            run_cmd,
            timeout=10800,
            log_path=os.path.join(self.results_root, "run.log")
        )

        if not success:
            logger.error("AQT failed to get hybrid quant schema.")
            # 打印子进程 stdout 末尾内容，便于定位 launch.py 的真实报错
            # （shell.py 把 stdout 写入 run.log 但默认不回显到主日志）
            if stdout:
                tail = "\n".join(stdout.splitlines()[-50:])
                logger.error(f"AQT launch stdout (tail 50 lines):\n{tail}")
            if stderr:
                logger.error(f"AQT launch stderr:\n{stderr}")

        return hybrid_quant_schema_path, hybrid_quant_schema_re_path
