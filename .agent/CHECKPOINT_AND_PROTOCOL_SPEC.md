# 底座、协议红线与一次性预检

> 预检只做一次、全自动，结果写入 `$FERMATA_DATA_ROOT/<benchmark>/<track>/meta/audit_gate0_and_overlap.json`，
> 随最终报告交付，不需要单独汇报。任意一项不通过就停下来修，不要带病开跑。

## 一、底座矩阵（锁定于 `configs/libero_checkpoints.yaml`）

| 基准 | Track | Hugging Face 仓库 | 动作头 | 用途 |
| :--- | :--- | :--- | :--- | :--- |
| LIBERO-Pro（`Zxy-MLlab/LIBERO-PRO`，5 类扰动 Zero-Shot） | `main` | `StarVLA/Qwen3-VL-OFT-LIBERO-4in1` | Qwen3-VL-4B + OFT | **唯一主测底座**（与 RoboTwin 2.0 主底座同构，仅在原版 LIBERO 四套件上训练） |
| LIBERO-Pro | `pi_ablation` | `StarVLA/Qwen3-VL-PI-LIBERO-4in1` | Flow-Matching PI | 可选跨动作头消融（blake2b 滚动噪声） |
| LIBERO-Plus（`sylvestf/LIBERO-plus`，40 任务 × 7 维） | `A` | `StarVLA/VLAct_Qwen3PI_Libero_Plus_Finetune` | Qwen3-VL-4B + PI | **冲榜主底座，优先跑**（blake2b 滚动噪声） |
| LIBERO-Plus | `B` | `StarVLA/Qwen3-VL-OFT-LIBERO-4in1` | Qwen3-VL-4B + OFT | 同构 Zero-Shot 对照 |

**协议红线**：`VLAct_Qwen3PI_Libero_Plus_Finetune` 已在扰动数据上微调，**严禁**用于 LIBERO-Pro（启动器会直接报错）。

```bash
pip install -U "huggingface_hub[cli]"
export CHECKPOINT_DIR=${CHECKPOINT_DIR:-$FERMATA_ROOT/checkpoints}
huggingface-cli download StarVLA/Qwen3-VL-OFT-LIBERO-4in1 --local-dir "$CHECKPOINT_DIR/Qwen3-VL-OFT-LIBERO-4in1"
huggingface-cli download StarVLA/Qwen3-VL-PI-LIBERO-4in1  --local-dir "$CHECKPOINT_DIR/Qwen3-VL-PI-LIBERO-4in1"          # 仅 Pro 消融
huggingface-cli download StarVLA/VLAct_Qwen3PI_Libero_Plus_Finetune --local-dir "$CHECKPOINT_DIR/VLAct_Qwen3PI_Libero_Plus_Finetune"  # 仅 Plus Track A
huggingface-cli download Qwen/Qwen3-VL-4B-Instruct --local-dir "$CHECKPOINT_DIR/Qwen3-VL-4B-Instruct"
```

已登记的底座文件（`OFT_release` / `PI_release`）要与 `configs/provenance.json` 中的 sha256 逐一比对；
Track A 目录下自动取步数最大的 `steps_*_pytorch_model.pt`。实际使用的文件名与 sha256 写入 `meta/run_card.json`。

## 二、动作契约（已实现，与 StarVLA 官方 LIBERO 客户端一致，不要重复实现）

* 输入 `[agentview, wrist]` 两张图，180° 翻转后缩放到 224×224，不传 `state`。
* `unnorm_key` 优先取 `franka`；底座统计文件只有一个键时自动使用该键，有多个键且不含 `franka` 时报错。
* 夹爪 `open_gripper ∈ [0,1]`（1 = 张开）映射为 LIBERO 的 `1 - 2·(g > 0.5)`。
* 每次查询执行前 8 步（`FERMATA_LIBERO_EXECUTE_HORIZON` 可覆盖）；`reset` 后等待 10 步空动作；环境种子 7。

如果 Stage 1 中 Train 侧的纯 S1 成功率明显低于该底座的公开成绩，先逐项核对本节，再继续。

## 三、协议红线

### ① Gate 0 零漂移

`disable_adapter()` 下 ACT 输出与原始权重的 `max_abs_diff == 0.0`（严格等于 0）。PI 头额外验证：同一
`(episode_key, replan_idx)` 两次推理逐比特相同，且全局 RNG 不变（`fermata/core/rolling_noise.py`）。

### ② 初态与种子物理隔离（6-check）

| 基准 | Train | Dev | 官方盲测 Eval |
| :--- | :--- | :--- | :--- |
| LIBERO-Pro | `--split train`：init `15..49`，seed 7 | `--split dev`：init `10..14` | `--split eval`：init `0..9`，seed 7 |
| LIBERO-Plus | `--split train`：init `1..49`，seed `>= 100` | 从 Train 中划出一个固定子集 | `--split eval`：官方 2,402 个实例，init 0，seed 7，各 1 次 |

不传 `--split` / `--init-states` 时默认就是 `eval`，所以**采样和训练命令必须显式写 `--split train`**。

6-check 必须全部为 `0`：Train∩Eval 初态、Train∩Eval 种子、Dev∩Eval 初态、快照 blake2b 哈希交集、
SFT/GRPO 数据 episode id 与 Eval 的交集、路由器 OOF 样本与 Eval 的交集。

### ③ 零特权 & 零任务名硬编码

策略 / 监视器 / 路由器只读纯 RGB + 公开 Franka 本体（7 维关节 + 1 维夹爪）+ 公开相机标定；`check_success()` 只用于打分。
LIBERO 全链路绑定单臂 `franka_libero`。`python -m fermata.audit.static_compliance --no-write` 必须 0 违规。

## 四、一次性预检（自动执行，结果写审计 JSON）

```bash
export CUDA_VISIBLE_DEVICES=""
pytest -q && python -m fermata.audit.static_compliance --no-write
scripts/run_libero_pro.sh check        # 或 scripts/run_libero_plus.sh check
```

另加 GPU 上的 Gate 0 复核（真实底座），以及 6-check。审计 JSON 最少字段：

```json
{
  "benchmark": "libero_pro | libero_plus", "track": "main | pi_ablation | A | B",
  "checkpoint": {"hf_repo": "...", "revision": "...", "file": "...", "sha256": "...", "unnorm_key_used": "..."},
  "gate0": {"max_abs_diff_act_disabled": 0.0, "rolling_noise_bitexact": true, "global_rng_untouched": true},
  "isolation_check": {"libero_module_file": "...", "libero_config_path": "..."},
  "overlap_6check": {"train_eval_states": 0, "train_eval_seeds": 0, "dev_eval_states": 0,
                     "snapshot_hash": 0, "sft_grpo_episodes": 0, "router_oof": 0},
  "static_audit": {"passed": true, "gt_violations_count": 0, "task_hack_violations_count": 0}
}
```
