# 底座下载、四道开机红线与物理协议核验单

> [!CAUTION]
> 四道红线中任意一项未通过，**禁止**开跑全量评测或训练。所有核验产物写入
> `reports/audit_gate0_and_overlap.json`，随报告一并交付。

## 一、底座矩阵（锁定于 `configs/libero_checkpoints.yaml`）

| 基准 | Track | Hugging Face 仓库 | 动作头 | 用途 |
| :--- | :--- | :--- | :--- | :--- |
| LIBERO-Pro（`Zxy-MLlab/LIBERO-PRO`，5 类扰动 Zero-Shot） | `main` | `StarVLA/Qwen3-VL-OFT-LIBERO-4in1` | Qwen3-VL-4B + OFT 回归头 | **唯一主测底座**（与 RoboTwin 2.0 主底座 `Qwen3-VL-OFT-RoboTwin2-All` 同构，仅在原版 LIBERO 四套件上训练） |
| LIBERO-Pro | `pi_ablation` | `StarVLA/Qwen3-VL-PI-LIBERO-4in1` | Flow-Matching PI 头 | 可选跨动作头消融（必须启用 blake2b 滚动噪声） |
| LIBERO-Plus（`sylvestf/LIBERO-plus`，40 任务 × 7 维扰动） | `A` | `StarVLA/VLAct_Qwen3PI_Libero_Plus_Finetune` | Qwen3-VL-4B + PI 头 | **冲榜主底座，优先跑**（blake2b 滚动噪声） |
| LIBERO-Plus | `B` | `StarVLA/Qwen3-VL-OFT-LIBERO-4in1` | Qwen3-VL-4B + OFT | 同构 Zero-Shot 大跨度对照（次优跑，对齐 Fig. 1 与 RoboTwin / LIBERO-Pro） |

**协议红线**：`VLAct_Qwen3PI_Libero_Plus_Finetune` 已在扰动数据上微调，**严禁**用于 LIBERO-Pro。
`benchmarks/common/libero_protocol.py::check_protocol` 会直接抛错，不要绕过它。

### 下载命令

```bash
pip install -U "huggingface_hub[cli]"
export CHECKPOINT_DIR=${CHECKPOINT_DIR:-$FERMATA_ROOT/checkpoints}
huggingface-cli download StarVLA/Qwen3-VL-OFT-LIBERO-4in1 --local-dir "$CHECKPOINT_DIR/Qwen3-VL-OFT-LIBERO-4in1"
huggingface-cli download StarVLA/Qwen3-VL-PI-LIBERO-4in1  --local-dir "$CHECKPOINT_DIR/Qwen3-VL-PI-LIBERO-4in1"      # 仅 Pro 消融
huggingface-cli download StarVLA/VLAct_Qwen3PI_Libero_Plus_Finetune --local-dir "$CHECKPOINT_DIR/VLAct_Qwen3PI_Libero_Plus_Finetune"  # 仅 Plus Track A
huggingface-cli download Qwen/Qwen3-VL-4B-Instruct --local-dir "$CHECKPOINT_DIR/Qwen3-VL-4B-Instruct"
```

下载后核对：

* `configs/provenance.json` 中已登记 `OFT_release`（revision `39177146…`，`checkpoints/steps_50000_pytorch_model.pt`）
  与 `PI_release`（revision `a461ce26…`，`checkpoints/steps_100000_pytorch_model.pt`）的文件 sha256，必须逐一比对一致。
* `VLAct_Qwen3PI_Libero_Plus_Finetune` 目录下若有多个 `steps_*_pytorch_model.pt`，运行时自动取步数最大者
  （`fermata.runtime.resolve_checkpoint_file`）；把实际使用的文件名和 sha256 写入审计 JSON。
* 读取每个底座的 `dataset_statistics.json`，确认 `configs/embodiments/franka_libero.yaml` 中的
  `unnorm_key: franka` 确实是其中的键；若不是，在你的分支上修正 YAML，并在报告中写明。

---

## 二、四道开机红线

### ① Gate 0 零漂移

* `disable_adapter()` 下 ACT 输出与原始发布权重的 `max_abs_diff == 0.0`（不是“接近 0”，必须严格等于 0）。
  先跑 `pytest tests/test_gate0_zero_drift.py tests/test_embodiments_and_backbones.py -v`（纯 CPU），
  再在 GPU 上用真实底座复核一次。
* PI 头（`pi_ablation` / Track A）额外验证：同一 `(episode_key, replan_idx)` 两次推理的动作块逐比特相同，
  且推理前后全局 RNG 状态不变（`fermata/core/rolling_noise.py::rolling_noise_scope`）。

### ② Gate A & C 渲染与朝向冒烟

逐项打勾，结果写入审计 JSON：

- [ ] `MUJOCO_GL=egl`，`agentview_image` / `robot0_eye_in_hand_image` 非黑屏（像素均值 > 5）。
- [ ] 图像做 `[::-1, ::-1]` 180° 翻转（`LiberoMujocoAdapter.public_observation` 已实现，禁止重复翻转）。
- [ ] `reset` 后执行 10 步空动作 `[0,0,0,0,0,0,-1]` 等待物体落稳（`--num-steps-wait 10`）。
- [ ] 动作契约与 StarVLA 官方 LIBERO 客户端一致（已实现，冒烟时逐项确认，不要重复实现）：
      输入为 `[agentview, wrist]` 两张图，缩放到 224×224，不传 `state`（`franka_libero.yaml` 中 `image_size` / `pass_state`）；
      `unnorm_key` 优先取 `franka`，若底座统计文件里只有一个键则自动使用它，有多个键且不含 `franka` 时直接报错
      （`fermata.runtime.resolve_unnorm_key`，把实际使用的键记入审计 JSON）；
      夹爪 `open_gripper∈[0,1]`（1=张开）由 `policy_chunk_to_env` 映射为 LIBERO 的 `1 - 2·(g>0.5)`（-1 张开 / +1 闭合）；
      每次查询只执行前 `execute_horizon=8` 步（`FERMATA_LIBERO_EXECUTE_HORIZON` 可覆盖）；环境种子 `seed=7`。
- [ ] `sim.get_state().flatten()` -> `set_state_from_flattened()` 重放误差 `< 1e-14`。
- [ ] 先在非盲测数据上跑 `libero_spatial` 10 局纯 S1（命令见各自 Prompt 第 2 节）：成功率达到正常高分（≥ 80%–90%）后，
      才允许开跑全量。

### ③ 6-Check 严格初态物理隔离

**LIBERO-Pro**（每任务 50 个 init_states）：

| 集合 | init_states | 用途 |
| :--- | :--- | :--- |
| Train | `15..49` | 采样、SFT / RFT / GRPO、路由器拟合 |
| Dev | `10..14` | MECE 诊断与迭代 |
| **Eval（官方盲测）** | **`0..9`** | 只用于最终单趟出表 |

**严禁**任何 `0..9` 的数据（轨迹、隐状态、成败标签）进入训练或路由拟合。

启动器用 `--split train|dev|eval` 锁定上述范围（`--split eval` = `--init-states 0:10 --seed 7`）；
不传 `--split` / `--init-states` 时默认就是官方盲测 `eval`，所以**采样和训练时必须显式写 `--split train`**。

**LIBERO-Plus**：官方协议是每个评测实例只跑 1 次，初态索引 0，种子 7（`configs/libero_plus/matrix.json`，与 StarVLA
官方 `num_trials_per_task=1` 一致）。官方 2,402 个评测实例整体封存为只读盲测集（`--split eval`）；训练只在物理不相交的
初态索引 `1..49` 与种子 `>= 100` 上采样（`--split train`）。

6-check（每项都必须 `overlap == 0`）：

1. Train 与 Eval 的 `(task, init_state)` 交集；
2. Train 与 Eval 的扰动种子交集；
3. Dev 与 Eval 的 `(task, init_state)` 交集；
4. Train / Dev 与 Eval 的 `sim.get_state()` 快照哈希交集（blake2b 摘要）；
5. Code-LoRA SFT / GRPO 数据集中出现的 episode id 与 Eval 的交集；
6. 路由器 OOF 拟合样本与 Eval 的交集。

### ④ 零特权 & 零任务名硬编码

* 策略输入只允许：纯 RGB（`agentview` + `robot0_eye_in_hand`）+ 公开 Franka 本体状态（7 维关节 + 1 维夹爪开度）
  + 公开相机标定。`env.check_success()` 只能用于打分，永远不能喂给策略、监视器或路由器。
* LIBERO 全链路必须绑定单臂 `franka_libero` 构型（`tests/test_embodiments_and_backbones.py` 已有回归断言）。
* `python -m fermata.audit.static_compliance --no-write` 必须 `passed: true`、`gt_violations_count == 0`、
  `task_hack_violations_count == 0`。

---

## 三、审计 JSON 最小字段（`reports/audit_gate0_and_overlap.json`）

```json
{
  "benchmark": "libero_pro | libero_plus",
  "track": "main | pi_ablation | A | B",
  "checkpoint": {"hf_repo": "...", "revision": "...", "file": "...", "sha256": "..."},
  "gate0": {"max_abs_diff_act_disabled": 0.0, "rolling_noise_bitexact": true, "global_rng_untouched": true},
  "gate_a_c": {"egl_nonblack": true, "flip_180": true, "settle_steps": 10, "unnorm_key": "franka",
               "execute_horizon": 8, "replay_max_err": 0.0, "spatial_first10_s1_sr": 0.0},
  "overlap_6check": {"train_eval_states": 0, "train_eval_seeds": 0, "dev_eval_states": 0,
                     "snapshot_hash": 0, "sft_grpo_episodes": 0, "router_oof": 0},
  "static_audit": {"passed": true, "gt_violations_count": 0, "task_hack_violations_count": 0}
}
```
