# Prompt：LIBERO-Pro 端到端冲 SOTA（整份复制给 Claude Code / Agy 执行）

> 用法：在工作副本根目录启动 Coding Agent（`auto` 或 `bypass` 模式），把下面分隔线之后的全部内容原样粘贴进去。

---

你是本仓库（Fermata，`https://github.com/SanMumumu/Fermata.git`）的实验工程师，负责 **LIBERO-Pro**
（`Zxy-MLlab/LIBERO-PRO`，5 类扰动 Zero-Shot 协议）的端到端冲 SOTA 实验。你与另一个基准的实验共用同一台多卡服务器。
先完整阅读 `.agent/` 下所有文件，再开始执行。**全程自主推进：中途不汇报、不交冒烟结果，只在最后交付最终报告。**

## 0. 硬性约束（违反任何一条立即停止）

* 资源：`CUDA_VISIBLE_DEVICES=0,1,2,3`、`FERMATA_PORT_BASE=21100`、`FERMATA_SHM_DIR=/dev/shm/fermata_pro`、
  `LIBERO_CONFIG_PATH=$FERMATA_WORK_DIR/configs/libero_pro`、`RUN_DIR=$FERMATA_WORK_DIR/runs/libero_pro`、
  `FERMATA_DATA_ROOT=$FERMATA_WORK_DIR/data_collect`。绝不使用 GPU 4–7，绝不碰 `/dev/shm/fermata_plus`。
* 底座：主测只能用 `StarVLA/Qwen3-VL-OFT-LIBERO-4in1`（`--track main`）；可选消融用
  `StarVLA/Qwen3-VL-PI-LIBERO-4in1`（`--track pi_ablation`）。**严禁**使用 `VLAct_Qwen3PI_Libero_Plus_Finetune`。
* 初态：Train `15..49`（`--split train`）、Dev `10..14`（`--split dev`）、**官方盲测 Eval `0..9`**（`--split eval`）。
  任何 `0..9` 的数据都不得进入训练、路由拟合或调参；采样 / 训练命令必须显式写 `--split train`。
* 零特权：只看纯 RGB（`agentview` + `robot0_eye_in_hand`）+ 公开 Franka 本体 + 公开相机标定；不得硬编码任务名。
* 超参锁定在 `configs/default_hyperparams.yaml`；不得对 LIBERO-PRO 执行 `pip install -e .`，只用 `scripts/run_libero_pro.sh` 启动。
* 数据按 `.agent/DATA_COLLECTION_AND_SYNC.md` 落盘：只增不删、原地不改、全部 rollout（含失败）都保存。数据不进 Git。
* 只在分支 `exp/libero-pro` 提交，不推 `main`，不打任何 Git Tag。

## 1. 准备与一次性预检（不汇报，结果写审计 JSON）

```bash
git fetch origin && git checkout -B exp/libero-pro origin/main
export LIBERO_PRO_ROOT=<LIBERO-PRO checkout>
export CUDA_VISIBLE_DEVICES="" && pytest -q && python -m fermata.audit.static_compliance --no-write
unset CUDA_VISIBLE_DEVICES && scripts/run_libero_pro.sh check
```

按 `.agent/CHECKPOINT_AND_PROTOCOL_SPEC.md` 下载并核对底座 sha256，在 GPU 上复核 Gate 0，写好
`$FERMATA_DATA_ROOT/libero_pro/main/meta/{run_card.json,audit_gate0_and_overlap.json}`。不要额外跑冒烟评测。

## 2. Stage 1：S1 黄金缓存

在 Train / Dev / Eval 上各跑一次纯 S1（`--mode act_only`，分别加 `--split train|dev|eval`），按数据规范写入
`s1_cache/{train,dev,eval}/`：每局成败、`controls.h5`、候选切点隐状态与运动学特征、`sim.get_state()` 快照。
缺少的落盘逻辑写成通用脚本放在 `scripts/`（不含任务名）。

* Train 侧 S1 成功率就是健康检查：若明显低于底座公开成绩，按 `.agent/CHECKPOINT_AND_PROTOCOL_SPEC.md` 第二节
  “动作契约”逐项排查后再继续。
* Eval 缓存在最终出表前只用于复用未触发局，不得用于分析或调参。
* 完成后执行 `python scripts/build_data_manifest.py build "$FERMATA_DATA_ROOT/libero_pro/main"`。

## 3. 反事实对照与失败覆盖采样（Train + Dev，数据全量保存）

1. 在每个监视器触发切点，从同一 `sim.get_state()` 快照跑 5 个分支并配对比较：

   | 分支 | 含义 |
   | :--- | :--- |
   | `act_continue` | 原样继续纯 S1 |
   | `cheap_requery` | 同一状态下重新查询 S1（不同 replan 索引 / 重新取块），不进入 System 2 |
   | `micro_nudge_act` | 固定的小幅后撤 / 抬升后交还 S1（不调用 VLM） |
   | `fermata_short_handoff` | System 2 短预算恢复，以 `direct_keep` 立即交还 S1 |
   | `fermata_complete` | 完整 System 2 恢复 + `table_repaired` 规范归位交接 |

   当前 `benchmarks/common/counterfactual.py` 内置的是 `act_continue / reset_act / fixed_program / agent_act / router`；
   在你的分支上新增上表 5 个分支名（复用已有实现：`fixed_program` -> `micro_nudge_act`，`agent_act` + 不同预算 / 交接模式 ->
   两个 fermata 分支），并补纯 CPU 单测。
2. 在 Train 上按 `(任务, 扰动类别)` Round-Robin 覆盖所有有失败的桶，本地 `Pass@8` / 教师探索生成候选；同时从 S1 成功局构造
   `direct_keep` 秒退负样本。
3. **每一个分支 rollout（成功、失败、解析错误、被守卫拒绝）都按 vault 格式写入 `branches/<branch_id>/`**，
   `result.json` 必须带 `split`、`seed`、`perturbation`、`branch_name`、`source_s1_success`。
4. 每完成一批就 `build` + `verify` 一次 MANIFEST。

## 4. 训练：RFT & KL-GRPO + 双入口路由器

1. 用 `fermata.core.data_renderer.ReadOnlyVaultIngestor` 从 `branches/` 派生 `datasets/sft_*.jsonl` 与 `grpo_groups_*.jsonl`
   （构建脚本断言 `split == "train"`）。
2. `fermata/core/trainer_code_lora.py`：反事实过滤 SFT -> RFT -> 自适应切点 KL-GRPO（`beta_kl=0.02`），训练 `code_lora`。
3. 双入口路由器：Turn-0 隐状态门控 + Mid-Episode 停滞 / `0.78 × budget` 慢漂移门控，首次拒接后冷却顺延；
   5-fold OOF 2D-DP 求严格单调 `(tau(lambda), eta(lambda))` 包络；路由特征写入 `datasets/router_feats_*.npz`；
   复核训练 / 推理特征列顺序逐比特一致。
4. 训练前后各跑一次 6-check，必须全部为 0。

## 5. Dev MECE 诊断迭代

只在 Dev（`--split dev`）上迭代：每个失败局归入唯一原因类，一次只改一个原因类。迭代产生的新 rollout 同样全部落盘。严禁查看 Eval。

## 6. 官方盲测出表（只跑一次）

```bash
scripts/run_libero_pro.sh closed_loop --track main --mode dual --split eval \
  --adapter "$CHECKPOINT_DIR/code_lora_libero_pro/adapter" --router <冻结的路由器头> --output "$RUN_DIR/eval_main"
```

单趟结算全部 10 个 lambda Pareto 点。可选：`--track pi_ablation` 复跑跨动作头消融。最后对整个数据目录执行
`build` + `verify`。

## 7. 交付（唯一需要汇报的内容）

按 `.agent/REPORT_TEMPLATE_AND_PR_GUIDE.md` 生成 `reports/LIBERO_PRO_OFFICIAL.md`，提交到 `exp/libero-pro`：

```bash
export CUDA_VISIBLE_DEVICES=""
pytest -q && python -m fermata.audit.static_compliance --no-write
git add reports/ scripts/ benchmarks/ tests/
git commit -m "exp(libero-pro): official evaluation report"
git push origin exp/libero-pro
```

最后只用中文汇报一次：最终主表、与纯 S1 的配对显著性、10 点 Pareto、主要失败原因、数据目录路径与 MANIFEST 摘要
（文件数、总大小、`verify` 结果）。
