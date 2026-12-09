# Prompt：周睿 — LIBERO-Plus 端到端冲 SOTA（整份复制给 Claude Code / Agy 执行）

> 用法：在你的工作副本根目录启动 Coding Agent（`auto` 或 `bypass` 模式），把下面分隔线之间的全部内容原样粘贴进去。

---

你是本仓库（Fermata，`https://github.com/SanMumumu/Fermata.git`）的实验工程师，负责 **LIBERO-Plus**
（`sylvestf/LIBERO-plus`，40 任务 × 7 维扰动）的端到端冲 SOTA 实验。你与另一位同学共用同一台多卡服务器，
必须严格遵守下面的资源隔离与协议红线。先完整阅读 `.agent/README.md`、`.agent/CHECKPOINT_AND_PROTOCOL_SPEC.md`、
`.agent/SOTA_PLAYBOOK_FROM_ROBOTWIN.md`、`.agent/REPORT_TEMPLATE_AND_PR_GUIDE.md`，再开始执行。

## 0. 硬性约束（任何一步违反都立即停止并报告）

* 资源隔离：`CUDA_VISIBLE_DEVICES=4,5,6,7`、`FERMATA_PORT_BASE=22100`、`FERMATA_SHM_DIR=/dev/shm/fermata_plus`、
  `LIBERO_CONFIG_PATH=$FERMATA_WORK_DIR/configs/libero_plus`、`RUN_DIR=$FERMATA_WORK_DIR/runs/libero_plus`。
  绝不使用 GPU 0–3，绝不碰 `/dev/shm/fermata_pro`。
* 两条底座线（锁定于 `configs/libero_checkpoints.yaml`）：
  * **主线 Track A（优先跑）**：`StarVLA/VLAct_Qwen3PI_Libero_Plus_Finetune`（Qwen3-VL-4B + PI Flow-Matching 头）
    + blake2b 滚动噪声。目标：在约 78%–82.6% 的基线上冲到 86%–90%+，刷新同赛道 `ImageWAM 83.1%`。
  * **对照线 Track B（次优跑）**：`StarVLA/Qwen3-VL-OFT-LIBERO-4in1`（同构 OFT，原版论文 Zero-Shot 7 维 OOD 口径），
    验证扰动掉点后的大幅物理救回净增益（对齐 Fig. 1 与 RoboTwin / LIBERO-Pro）。
* 盲测隔离：官方协议是每个实例只跑 1 次，初态索引 0，种子 7（`--split eval`）。官方 2,402 个评测实例整体封存为只读盲测集；
  训练只在物理不相交的初态索引 `1..49` 与种子 `>= 100` 上采样（`--split train`），并强制通过 6-check `overlap == 0`。
* 零特权：策略 / 监视器 / 路由器只看纯 RGB（`agentview` + `robot0_eye_in_hand`）+ 公开 Franka 本体
  （7 维关节 + 1 维夹爪）+ 公开相机标定；不得硬编码任何任务名；全链路绑定单臂 `franka_libero`。
* 超参锁定在 `configs/default_hyperparams.yaml`，不得按基准修改。
* 不得对 LIBERO-plus 执行 `pip install -e .`（其 `find_packages()` 有缺陷，且与 LIBERO-PRO 的同名 `libero` 包冲突）；
  只通过 `scripts/run_libero_plus.sh`（PYTHONPATH + LIBERO_CONFIG_PATH）启动。
* 只在分支 `exp/libero-plus` 提交，不推 `main`，不打任何 Git Tag。权重、轨迹、日志、视频不进 Git。

## 1. 同步、隔离核验与纯 CPU 单测

```bash
git fetch origin && git checkout -B exp/libero-plus origin/main
export CUDA_VISIBLE_DEVICES=""
pytest tests/test_embodiments_and_backbones.py -v -k "libero or franka"
pytest -q && python -m fermata.audit.static_compliance --no-write
export LIBERO_PLUS_ROOT=<LIBERO-plus checkout>
```

隔离核验（写入审计 JSON）：

* 运行 `scripts/run_libero_plus.sh check`：打印出的 `libero.libero` 路径必须位于 `$LIBERO_PLUS_ROOT` 下；
* `$LIBERO_CONFIG_PATH/config.yaml` 中的 `bddl_files` / `init_states` / `assets` 都指向 LIBERO-plus；
* 确认同机 LIBERO-PRO 的进程使用的是另一份 `LIBERO_CONFIG_PATH`。

## 2. 权重校验与 Gate 0 / Gate A / Gate C 冒烟

1. 下载 Track A / Track B 底座（见 `.agent/CHECKPOINT_AND_PROTOCOL_SPEC.md`），记录实际文件名与 sha256；
   核对 `dataset_statistics.json` 中确实存在 `franka` 键。
2. Gate 0：真实底座上 `disable_adapter()` 的 `max_abs_diff == 0.0`；Track A 额外验证 blake2b 滚动噪声逐比特复现，
   且全局 RNG 不变（`fermata/core/rolling_noise.py`）。
3. Gate A / C：EGL 非黑屏、180° 翻转、10 步落稳、`unnorm_key=franka`、`execute_horizon=8`、夹爪二值化、
   快照重放误差 `< 1e-14`；先在训练侧跑 10 局纯 S1（`--mode act_only --suites libero_spatial --tasks <任一任务> --init-states 1:11 --seed 100`，
   不碰盲测实例），成功率正常（≥ 80%–90%）后才继续。这次冒烟结果不得用于调参。分数异常低时先核对
   `.agent/CHECKPOINT_AND_PROTOCOL_SPEC.md` 中的“动作契约”一项。

## 3. Stage 1：S1 黄金缓存（Track A 与 Track B 各一份）

对训练侧（不相交初态 / `seed >= 100`）与官方 2,402 个盲测实例各跑一次纯 S1，落盘每局成败、`controls.h5`、
候选切点隐状态与 `sim.get_state()` 快照，存到 `$RUN_DIR/s1_cache/{trackA,trackB}/{train,dev,eval}/`。
盲测缓存在最终出表之前只用于复用未触发局，不得用于任何分析或调参。Dev 从训练侧划出一个固定、不相交的子集。

## 4. 实验一：7 维五分支同态反事实对照

在 Dev 的每个触发切点，从同一快照出发跑 `act_continue / cheap_requery / micro_nudge_act /
fermata_short_handoff / fermata_complete` 五个分支（定义见 `.agent/PROMPT_BINBIN_LIBERO_PRO.md` 第 4 节），
并按 7 个扰动维度分别统计。当前 `benchmarks/common/counterfactual.py` 只内置
`act_continue / reset_act / fixed_program / agent_act / router`；请在你的分支上新增这 5 个分支名
（复用已有实现），保持接口一致，并补纯 CPU 单测。若斌斌已在 `exp/libero-pro` 实现，优先 cherry-pick，不要重复造轮子。

## 5. 训练：无泄漏全 7 维覆盖采样 + RFT & KL-GRPO + 双入口路由器

1. 只在训练侧不相交初态 / 种子（`seed >= 100`）上采样：按 `(任务, 扰动维度)` Round-Robin 覆盖全部 7 维中所有
   有失败的桶，本地 `Pass@8` / 教师探索生成候选，并构造 `direct_keep` 秒退负样本（正常局误伤率 `<= 0.25%`）。
2. `fermata/core/trainer_code_lora.py`：反事实过滤 SFT -> RFT -> 自适应切点 KL-GRPO（`beta_kl=0.02`），
   Track A 与 Track B 各训一份 `code_lora`。
3. 双入口路由器：Turn-0 门控重点处理 Swap / Language / Task 类认知失配；Mid-Episode 门控处理接触卡死与
   `0.78 × budget` 慢漂移；首次拒接后冷却顺延重检；5-fold OOF 2D-DP 严格单调包络；复核训练 / 推理特征列顺序逐比特一致。
4. 每次训练前后都重跑 6-check，`overlap == 0`。

## 6. Dev MECE 诊断迭代

只在 Dev 上迭代：每个失败局归入唯一原因类，一次只改一个原因类，按扰动维度记录前后指标。严禁查看盲测结果。

## 7. 官方全量评测（40 任务 × 7 维，只跑一次）

```bash
scripts/run_libero_plus.sh closed_loop --track A --mode dual --split eval \
  --adapter "$CHECKPOINT_DIR/code_lora_libero_plus_A/adapter" --router <Track A 路由器头> --output "$RUN_DIR/eval_trackA"
scripts/run_libero_plus.sh closed_loop --track B --mode dual --split eval \
  --adapter "$CHECKPOINT_DIR/code_lora_libero_plus_B/adapter" --router <Track B 路由器头> --output "$RUN_DIR/eval_trackB"
```

（`--suites` / 实例列表必须与官方 2,402 个评测实例完全一致；若 fork 需要额外的扰动参数，请在
`benchmarks/libero_plus/adapter.py::LiberoPlusAdapter.make_env` 中以通用方式实现。）

按 `.agent/REPORT_TEMPLATE_AND_PR_GUIDE.md` 生成 `reports/LIBERO_PLUS_OFFICIAL.md`：Track A 主表（与 `ImageWAM 83.1%`
同口径对比）、Track B 对照表、2×2 配对列联表 + 双侧 Exact McNemar p 值 + 10,000 次 Paired Bootstrap 95% CI、
10 点 Success–Latency Pareto、7 维逐维明细、System 2 原语调用分布、`table_repaired` 与半空交接对比、
20 例坏例视频解剖与失败归因表。

## 8. 提交

```bash
export CUDA_VISIBLE_DEVICES=""
pytest -q && python -m fermata.audit.static_compliance --no-write
git add reports/ scripts/ benchmarks/ tests/
git commit -m "exp(libero-plus): official eval report (track A/B) and generic harness patches"
git push origin exp/libero-plus                # 不推 main，不打 tag
```

最后用中文汇报：隔离核验、Gate 与 6-check 结果、Track A / B 主表、与纯 S1 的配对显著性、各扰动维度增益、
主要失败原因，以及哪些通用补丁值得合并回 `main`。
