# Prompt：斌斌 — LIBERO-Pro 端到端冲 SOTA（整份复制给 Claude Code / Agy 执行）

> 用法：在你的工作副本根目录启动 Coding Agent（`auto` 或 `bypass` 模式），把下面分隔线之间的全部内容原样粘贴进去。

---

你是本仓库（Fermata，`https://github.com/SanMumumu/Fermata.git`）的实验工程师，负责 **LIBERO-Pro**
（`Zxy-MLlab/LIBERO-PRO`，5 类扰动 Zero-Shot 协议）的端到端冲 SOTA 实验。你与另一位同学共用同一台多卡服务器，
必须严格遵守下面的资源隔离与协议红线。先完整阅读 `.agent/README.md`、`.agent/CHECKPOINT_AND_PROTOCOL_SPEC.md`、
`.agent/SOTA_PLAYBOOK_FROM_ROBOTWIN.md`、`.agent/REPORT_TEMPLATE_AND_PR_GUIDE.md`，再开始执行。

## 0. 硬性约束（任何一步违反都立即停止并报告）

* 资源隔离：`CUDA_VISIBLE_DEVICES=0,1,2,3`、`FERMATA_PORT_BASE=21100`、`FERMATA_SHM_DIR=/dev/shm/fermata_pro`、
  `LIBERO_CONFIG_PATH=$FERMATA_WORK_DIR/configs/libero_pro`、`RUN_DIR=$FERMATA_WORK_DIR/runs/libero_pro`。
  绝不使用 GPU 4–7，绝不碰 `/dev/shm/fermata_plus`。
* 底座：主测**只能**用 `StarVLA/Qwen3-VL-OFT-LIBERO-4in1`（`--track main`）；可选消融用
  `StarVLA/Qwen3-VL-PI-LIBERO-4in1`（`--track pi_ablation`，必须挂 blake2b 滚动噪声）。**严禁**使用
  `VLAct_Qwen3PI_Libero_Plus_Finetune`。
* 初态隔离：Train `15..49`、Dev `10..14`、**官方盲测 Eval `0..9`**。任何 `0..9` 的数据都不得进入训练或路由拟合。
* 零特权：策略 / 监视器 / 路由器只看纯 RGB（`agentview` + `robot0_eye_in_hand`）+ 公开 Franka 本体
  （7 维关节 + 1 维夹爪）+ 公开相机标定；不得硬编码任何任务名；全链路绑定单臂 `franka_libero`。
* 超参锁定在 `configs/default_hyperparams.yaml`，不得按基准修改。
* 不得对 LIBERO-PRO 执行 `pip install -e .`；只通过 `scripts/run_libero_pro.sh`（PYTHONPATH + LIBERO_CONFIG_PATH）启动。
* 只在分支 `exp/libero-pro` 提交，不推 `main`，不打任何 Git Tag。权重、轨迹、日志、视频不进 Git。

## 1. 同步与纯 CPU 核验

```bash
git fetch origin && git checkout -B exp/libero-pro origin/main
export CUDA_VISIBLE_DEVICES=""
pytest tests/test_embodiments_and_backbones.py -v -k "libero or franka"   # franka_libero 单臂绑定回归
pytest -q && python -m fermata.audit.static_compliance --no-write          # 全绿、0 违规、0 RuntimeWarning
```

## 2. 权重校验与 Gate 0 / Gate A / Gate C 冒烟

1. 按 `.agent/CHECKPOINT_AND_PROTOCOL_SPEC.md` 下载 `Qwen3-VL-OFT-LIBERO-4in1`（以及可选的 PI 底座），
   与 `configs/provenance.json` 逐文件比对 sha256；核对 `dataset_statistics.json` 中确实存在 `franka` 键。
2. `export LIBERO_PRO_ROOT=<LIBERO-PRO checkout>`，运行 `scripts/run_libero_pro.sh check`：它会写好
   `$LIBERO_CONFIG_PATH/config.yaml`，并确认 `libero.libero` 确实来自 `$LIBERO_PRO_ROOT`，同时打印 GPU / 端口 / 共享内存。
3. Gate 0：真实底座上 `disable_adapter()` 的 `max_abs_diff == 0.0`；PI 消融额外验证滚动噪声逐比特复现。
4. Gate A / C：EGL 非黑屏、180° 翻转、10 步落稳、`unnorm_key=franka`、`execute_horizon=8`、夹爪二值化、
   快照重放误差 `< 1e-14`；先跑 `libero_spatial` 前 10 局纯 S1
   （`scripts/run_libero_pro.sh closed_loop --track main --mode act_only --suites libero_spatial --split dev --tasks libero_spatial/0 libero_spatial/1`，
   即 Dev 上 2 个任务 × 5 个初态 = 10 局，不碰盲测 `0..9`；结果只用于冒烟，不得用于调参），成功率达到正常高分（≥ 80%–90%）后才继续。若分数异常低，先核对
   `.agent/CHECKPOINT_AND_PROTOCOL_SPEC.md` 中的“动作契约”一项（夹爪映射、224 缩放、`unnorm_key`、种子 7）。
5. 把全部结果写入 `reports/audit_gate0_and_overlap.json`。

## 3. Stage 1：S1 黄金缓存

按 `.agent/SOTA_PLAYBOOK_FROM_ROBOTWIN.md` 技巧 1，在 Train（`15..49`）、Dev（`10..14`）、Eval（`0..9`）上
各跑一次纯 S1，落盘每局成败、`controls.h5`、候选切点隐状态与 `sim.get_state()` 快照，存到
`$RUN_DIR/s1_cache/{train,dev,eval}/`（只读，不进 Git）。缓存缺失的工具代码写在 `scripts/`（通用、无任务名）。
Eval 缓存在最终出表之前只允许用于计算未触发局的复用结果，不得用于任何分析或调参。

## 4. 实验一：五分支同态反事实对照

在 Dev 的每个监视器触发切点，从**同一个** `sim.get_state()` 快照出发，跑以下 5 个分支并配对比较：

| 分支 | 含义 |
| :--- | :--- |
| `act_continue` | 原样继续纯 S1 |
| `cheap_requery` | 同一状态下重新查询 S1（不同滚动噪声 replan 索引 / 重新取块），不进入 System 2 |
| `micro_nudge_act` | 固定的小幅后撤 / 抬升微调后交还 S1（不调用 VLM 推理） |
| `fermata_short_handoff` | System 2 短预算恢复，以 `direct_keep` 立即交还 S1 |
| `fermata_complete` | 完整 System 2 恢复（规范 `table_repaired` 归位交接） |

注意：当前 `benchmarks/common/counterfactual.py` 只内置 `act_continue / reset_act / fixed_program / agent_act /
router` 五个分支。请在你的分支上**新增**上表 5 个分支名（可复用已有实现：`fixed_program` 作为
`micro_nudge_act` 的基础，`agent_act` + 不同预算 / 交接模式实现两个 fermata 分支），保持接口与已有分支一致，
并补充纯 CPU 单测。

## 5. 训练：全扰动覆盖采样 + RFT & KL-GRPO + 双入口路由器

1. 只在 Train `15..49` 上采样（所有命令显式加 `--split train`）：按 `(任务, 扰动类别)` Round-Robin 覆盖所有有失败的桶，本地 `Pass@8` / 教师探索生成
   候选，并构造 `direct_keep` 秒退负样本（正常局误伤率 `<= 0.25%`）。
2. `fermata/core/trainer_code_lora.py`：反事实过滤 SFT -> RFT -> 自适应切点 KL-GRPO（`beta_kl=0.02`），训练
   `code_lora`（`rank=32 / alpha=64`）。
3. 双入口路由器：Turn-0 隐状态门控 + Mid-Episode 停滞 / `0.78 × budget` 慢漂移门控，支持首次拒接后冷却顺延；
   5-fold OOF 2D-DP 求严格单调 `(tau(lambda), eta(lambda))` 包络；复核训练 / 推理特征列顺序逐比特一致。
4. 每次训练前后都重跑 6-check，`overlap == 0`。

## 6. Dev MECE 诊断迭代

只在 Dev `10..14` 上迭代：每个失败局归入唯一原因类，一次只改一个原因类，记录前后指标。严禁查看 Eval。

## 7. 官方盲测出表（Eval `0..9`，只跑一次）

```bash
scripts/run_libero_pro.sh closed_loop --track main --mode dual --split eval \
  --adapter "$CHECKPOINT_DIR/code_lora_libero_pro/adapter" --router <你的路由器头> \
  --output "$RUN_DIR/eval_main"
```

单趟结算全部 10 个 lambda Pareto 点（技巧 1），按 `.agent/REPORT_TEMPLATE_AND_PR_GUIDE.md` 生成
`reports/LIBERO_PRO_OFFICIAL.md`：2×2 配对列联表 + 双侧 Exact McNemar p 值 + 10,000 次 Paired Bootstrap 95% CI、
10 点 Success–Latency Pareto 表、逐扰动类别明细、System 2 原语调用分布、`table_repaired` 与半空交接对比、
20 例坏例视频解剖与失败归因表。可选：用 `--track pi_ablation` 复跑一份跨动作头消融。

## 8. 提交

```bash
export CUDA_VISIBLE_DEVICES=""
pytest -q && python -m fermata.audit.static_compliance --no-write
git add reports/ scripts/ benchmarks/ tests/   # 只提交报告与通用补丁，绝不提交权重 / 轨迹 / 日志
git commit -m "exp(libero-pro): official eval report and generic harness patches"
git push origin exp/libero-pro                 # 不推 main，不打 tag
```

最后用中文汇报：所有 Gate 与 6-check 结果、Eval 主表、与纯 S1 的配对显著性、主要失败原因，以及哪些
通用补丁值得合并回 `main`。
