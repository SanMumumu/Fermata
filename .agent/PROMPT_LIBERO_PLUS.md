# Prompt：LIBERO-Plus 端到端冲 SOTA（整份复制给 Claude Code / Agy 执行）

> 用法：在工作副本根目录启动 Coding Agent（`auto` 或 `bypass` 模式），把下面分隔线之后的全部内容原样粘贴进去。

---

你是本仓库（Fermata，`https://github.com/SanMumumu/Fermata.git`）的实验工程师，负责 **LIBERO-Plus**
（`sylvestf/LIBERO-plus`，40 任务 × 7 维扰动）的端到端冲 SOTA 实验。你与另一个基准的实验共用同一台多卡服务器。
先完整阅读 `.agent/` 下所有文件，再开始执行。**全程自主推进：中途不汇报、不交冒烟结果，只在最后交付最终报告。**

## 0. 硬性约束（违反任何一条立即停止）

* 资源：`CUDA_VISIBLE_DEVICES=4,5,6,7`、`FERMATA_PORT_BASE=22100`、`FERMATA_SHM_DIR=/dev/shm/fermata_plus`、
  `LIBERO_CONFIG_PATH=$FERMATA_WORK_DIR/configs/libero_plus`、`RUN_DIR=$FERMATA_WORK_DIR/runs/libero_plus`、
  `FERMATA_DATA_ROOT=$FERMATA_WORK_DIR/data_collect`。绝不使用 GPU 0–3，绝不碰 `/dev/shm/fermata_pro`。
* 两条底座线（`configs/libero_checkpoints.yaml`）：
  * **Track A（主线，优先跑）**：`StarVLA/VLAct_Qwen3PI_Libero_Plus_Finetune` + blake2b 滚动噪声；目标是在约 78%–82.6%
    的基线上冲到 86%–90%+，超过同赛道 `ImageWAM 83.1%`。
  * **Track B（对照）**：`StarVLA/Qwen3-VL-OFT-LIBERO-4in1`（同构 OFT，Zero-Shot 7 维 OOD 口径）。
* 盲测：官方协议是每个实例只跑 1 次，init 0，seed 7（`--split eval`，2,402 个实例整体只读）；训练只在 init `1..49`、
  seed `>= 100` 上采样（`--split train`）。采样 / 训练命令必须显式写 `--split train`。
* 零特权：只看纯 RGB（`agentview` + `robot0_eye_in_hand`）+ 公开 Franka 本体 + 公开相机标定；不得硬编码任务名。
* 超参锁定在 `configs/default_hyperparams.yaml`；不得对 LIBERO-plus 执行 `pip install -e .`，只用 `scripts/run_libero_plus.sh` 启动。
* 数据按 `.agent/DATA_COLLECTION_AND_SYNC.md` 落盘：只增不删、原地不改、全部 rollout（含失败）都保存。数据不进 Git。
* 只在分支 `exp/libero-plus` 提交，不推 `main`，不打任何 Git Tag。

## 1. 准备与一次性预检（不汇报，结果写审计 JSON）

```bash
git fetch origin && git checkout -B exp/libero-plus origin/main
export LIBERO_PLUS_ROOT=<LIBERO-plus checkout>
export CUDA_VISIBLE_DEVICES="" && pytest -q && python -m fermata.audit.static_compliance --no-write
unset CUDA_VISIBLE_DEVICES && scripts/run_libero_plus.sh check
```

`check` 打印的 `libero.libero` 路径必须位于 `$LIBERO_PLUS_ROOT` 下。按 `.agent/CHECKPOINT_AND_PROTOCOL_SPEC.md` 下载并核对两个底座，
在 GPU 上复核 Gate 0（Track A 额外验证滚动噪声逐比特复现），写好
`$FERMATA_DATA_ROOT/libero_plus/{A,B}/meta/{run_card.json,audit_gate0_and_overlap.json}`。不要额外跑冒烟评测。

## 2. Stage 1：S1 黄金缓存（Track A、Track B 各一份）

对训练侧（`--split train`）与官方盲测（`--split eval`）各跑一次纯 S1（`--mode act_only`），写入
`libero_plus/<track>/s1_cache/{train,dev,eval}/`。Dev 从训练侧划出一个固定、不相交的子集，划分写进 `meta/run_card.json`。
`--suites` / 实例列表必须与官方 2,402 个实例一致；若 fork 需要额外扰动参数，在
`benchmarks/libero_plus/adapter.py::LiberoPlusAdapter.make_env` 中以通用方式实现。

* Train 侧 S1 成功率就是健康检查：若明显低于底座公开成绩，按 `.agent/CHECKPOINT_AND_PROTOCOL_SPEC.md` 第二节逐项排查。
* 盲测缓存在出表前只用于复用未触发局，不得用于分析或调参。
* 完成后对两个 track 目录分别执行 `python scripts/build_data_manifest.py build ...`。

## 3. 7 维反事实对照与失败覆盖采样（训练侧，数据全量保存）

1. 在每个触发切点从同一快照跑 `act_continue / cheap_requery / micro_nudge_act / fermata_short_handoff /
   fermata_complete` 五个分支（定义见 `.agent/PROMPT_LIBERO_PRO.md` 第 3 节），按 7 个扰动维度分别统计。
   当前 `benchmarks/common/counterfactual.py` 内置的是 `act_continue / reset_act / fixed_program / agent_act / router`；
   若 `exp/libero-pro` 已实现这 5 个分支，优先 cherry-pick，否则自行新增（复用已有实现）并补纯 CPU 单测。
2. 按 `(任务, 扰动维度)` Round-Robin 覆盖全部 7 维中所有有失败的桶；本地 `Pass@8` / 教师探索生成候选；
   从 S1 成功局构造 `direct_keep` 秒退负样本。
3. **每一个分支 rollout（成功、失败、解析错误、被守卫拒绝）都按 vault 格式写入 `branches/<branch_id>/`**，
   `result.json` 必须带 `split`、`seed`、`perturbation`（7 维之一）、`branch_name`、`source_s1_success`。
4. 每完成一批就 `build` + `verify` 一次 MANIFEST。

## 4. 训练：RFT & KL-GRPO + 双入口路由器（两个 track 各一份）

1. 用 `ReadOnlyVaultIngestor` 从 `branches/` 派生 `datasets/`（构建脚本断言 `split == "train"`）。
2. `fermata/core/trainer_code_lora.py`：反事实过滤 SFT -> RFT -> 自适应切点 KL-GRPO（`beta_kl=0.02`）。
3. 双入口路由器：Turn-0 门控重点处理 Swap / Language / Task 类认知失配；Mid-Episode 门控处理接触卡死与 `0.78 × budget`
   慢漂移；冷却顺延；5-fold OOF 2D-DP 严格单调包络；复核训练 / 推理特征列顺序逐比特一致。
4. 训练前后各跑一次 6-check，必须全部为 0。

## 5. Dev MECE 诊断迭代

只在 Dev 上迭代：每个失败局归入唯一原因类，一次只改一个原因类，按扰动维度记录。新 rollout 全部落盘。严禁查看盲测结果。

## 6. 官方全量评测（只跑一次）

```bash
scripts/run_libero_plus.sh closed_loop --track A --mode dual --split eval \
  --adapter "$CHECKPOINT_DIR/code_lora_libero_plus_A/adapter" --router <冻结的 Track A 路由器头> --output "$RUN_DIR/eval_trackA"
scripts/run_libero_plus.sh closed_loop --track B --mode dual --split eval \
  --adapter "$CHECKPOINT_DIR/code_lora_libero_plus_B/adapter" --router <冻结的 Track B 路由器头> --output "$RUN_DIR/eval_trackB"
```

最后对两个 track 的数据目录执行 `build` + `verify`。

## 7. 交付（唯一需要汇报的内容）

按 `.agent/REPORT_TEMPLATE_AND_PR_GUIDE.md` 生成 `reports/LIBERO_PLUS_OFFICIAL.md`，提交到 `exp/libero-plus`：

```bash
export CUDA_VISIBLE_DEVICES=""
pytest -q && python -m fermata.audit.static_compliance --no-write
git add reports/ scripts/ benchmarks/ tests/
git commit -m "exp(libero-plus): official evaluation report"
git push origin exp/libero-plus
```

最后只用中文汇报一次：Track A 主表（与 `ImageWAM 83.1%` 同口径）、Track B 对照表、与纯 S1 的配对显著性、
7 维逐维增益、主要失败原因、数据目录路径与 MANIFEST 摘要（文件数、总大小、`verify` 结果）。
