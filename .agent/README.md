# `.agent/` — Fermata 冲 SOTA 作战目录（LIBERO-Pro / LIBERO-Plus）

> [!IMPORTANT]
> 本目录只供合作者把整份文件直接交给各自的 Coding Agent（Claude Code / Agy，`auto` 或 `bypass` 模式）执行。
> 实验结果回收完毕、正式开源前，请执行 `scripts/strip_agent_dir_for_release.sh`，一键移除本目录。
> 本目录**严禁**写入任何私人服务器 IP、用户名、代理端口或密钥（全仓扫描规则见下文“提交前自检”）。

| 文件 | 用途 |
| :--- | :--- |
| `README.md` | 总作战地图、6 步闭环、同机多人防撞车规范（本文件） |
| `CHECKPOINT_AND_PROTOCOL_SPEC.md` | 底座下载命令、四道开机红线、物理协议核验单 |
| `SOTA_PLAYBOOK_FROM_ROBOTWIN.md` | 从 RoboTwin / RoboDojo 提炼的 5 条冲 SOTA 实战技巧 |
| `PROMPT_BINBIN_LIBERO_PRO.md` | 斌斌：LIBERO-Pro 端到端完整 Prompt（可整份复制粘贴） |
| `PROMPT_ZHOURUI_LIBERO_PLUS.md` | 周睿：LIBERO-Plus 端到端完整 Prompt（可整份复制粘贴） |
| `REPORT_TEMPLATE_AND_PR_GUIDE.md` | 论文级交付模板、统计检验口径、分支与 PR 规范 |

---

## 一、6 步冲 SOTA 闭环（从 RoboTwin 2.0 / RoboDojo 原样迁移）

```mermaid
flowchart LR
    G0["0. 环境门禁 Gate 0 / A / C + 6-check 初态隔离"] --> S1["1. Stage 1 S1 黄金缓存（只跑一次纯 S1）"]
    S1 --> COV["2. 全任务 / 全扰动失败覆盖采样（Round-Robin + direct_keep 负样本）"]
    COV --> TR["3. Code LoRA：反事实过滤 SFT -> RFT -> KL-GRPO（beta_kl=0.02）"]
    TR --> RT["4. 双入口 2D-DP 单调路由器（Turn-0 + Mid-Episode，5-fold OOF）"]
    RT --> DEV["5. Dev MECE 坏例诊断迭代（只看 Dev）"]
    DEV -->|迭代| COV
    DEV --> EVAL["6. 官方盲测单趟出表（10 个 lambda Pareto 点 + 统计检验）"]
```

1. **环境门禁**：Gate 0（`disable_adapter()` 下 `max_abs_diff == 0.0`）、Gate A（渲染非黑屏）、Gate C
   （朝向 / 归一化 / 重放误差冒烟），以及 6-check 初态物理隔离 `overlap == 0`。任何一项不过，禁止开跑。
2. **两阶段极速黄金缓存**：Stage 1 全量只跑一次纯 S1，落盘每局成败、动作块、候选切点隐状态和
   `sim.get_state()` 快照；Stage 2 只用常驻热 Worker 池 `set_state` 秒级重放触发分支。
3. **零盲区失败覆盖采样**：先按 Round-Robin 覆盖每个“有失败的任务 × 扰动类别”，再补数量；同时从 S1
   成功局构造 `return_act('direct_keep')` 秒退负样本，把正常局误伤率压到 `<= 0.25%`。
4. **训练**：`fermata/core/trainer_code_lora.py`（反事实过滤 SFT + 自适应切点 KL-GRPO，`beta_kl=0.02`、
   `rank=32/alpha=64`，全部锁定在 `configs/default_hyperparams.yaml`，严禁按基准改超参）。
5. **路由器**：`fermata/core/router.py` + `fermata/harness/robotwin/router.py`（2D-DP 联合单调包络），
   参考 `fermata/harness/robodojo/router.py` 的双入口（Turn-0 + Mid-Episode）结构。
6. **出表**：只在官方盲测集上单趟结算全部 10 个 lambda 工作点，按
   `REPORT_TEMPLATE_AND_PR_GUIDE.md` 交付。

---

## 二、同服务器多人并行隔离规范（关键）

两人共用同一台多卡服务器时，**所有**资源都通过环境变量隔离：GPU、端口段、共享内存目录、LIBERO 配置目录、
输出目录。`scripts/run_libero_pro.sh` / `scripts/run_libero_plus.sh` 已内置以下默认值（均可被环境变量覆盖）。

| 资源 | LIBERO-Pro（斌斌） | LIBERO-Plus（周睿） |
| :--- | :--- | :--- |
| GPU | `CUDA_VISIBLE_DEVICES=0,1,2,3`（上半区） | `CUDA_VISIBLE_DEVICES=4,5,6,7`（下半区） |
| 端口段 | `FERMATA_PORT_BASE=21100` | `FERMATA_PORT_BASE=22100` |
| 共享内存 | `FERMATA_SHM_DIR=/dev/shm/fermata_pro` | `FERMATA_SHM_DIR=/dev/shm/fermata_plus` |
| LIBERO 配置 | `LIBERO_CONFIG_PATH=$FERMATA_WORK_DIR/configs/libero_pro` | `LIBERO_CONFIG_PATH=$FERMATA_WORK_DIR/configs/libero_plus` |
| LIBERO 源码 | `LIBERO_PRO_ROOT=<LIBERO-PRO checkout>` | `LIBERO_PLUS_ROOT=<LIBERO-plus checkout>` |
| 输出 | `RUN_DIR=$FERMATA_WORK_DIR/runs/libero_pro` | `RUN_DIR=$FERMATA_WORK_DIR/runs/libero_plus` |
| Git 分支 | `exp/libero-pro` | `exp/libero-plus` |

推荐每人各建一个独立工作副本（`FERMATA_WORK_DIR`），互不共享 `runs/`、`configs/libero_*` 和 `/dev/shm`：

```bash
# 斌斌
export FERMATA_WORK_DIR=$HOME/work/fermata_pro && git clone https://github.com/SanMumumu/Fermata.git "$FERMATA_WORK_DIR"
export CUDA_VISIBLE_DEVICES=0,1,2,3 FERMATA_PORT_BASE=21100 FERMATA_SHM_DIR=/dev/shm/fermata_pro
export LIBERO_CONFIG_PATH=$FERMATA_WORK_DIR/configs/libero_pro RUN_DIR=$FERMATA_WORK_DIR/runs/libero_pro

# 周睿
export FERMATA_WORK_DIR=$HOME/work/fermata_plus && git clone https://github.com/SanMumumu/Fermata.git "$FERMATA_WORK_DIR"
export CUDA_VISIBLE_DEVICES=4,5,6,7 FERMATA_PORT_BASE=22100 FERMATA_SHM_DIR=/dev/shm/fermata_plus
export LIBERO_CONFIG_PATH=$FERMATA_WORK_DIR/configs/libero_plus RUN_DIR=$FERMATA_WORK_DIR/runs/libero_plus
```

防撞车铁律：

* **永远不要**对 LIBERO-PRO 或 LIBERO-plus 执行 `pip install -e .`。两个 fork 都带顶层 `libero` 包，会互相覆盖；
  LIBERO-plus 的 `find_packages()` 本身也有缺陷。只通过 `PYTHONPATH` + `LIBERO_CONFIG_PATH` 隔离。
* 启动前运行 `nvidia-smi`，确认目标 GPU 空闲；绝不越界占用对方的半区。
* 常驻 Worker / 感知服务端口一律取 `FERMATA_PORT_BASE + offset`，禁止写死端口。
* 只清理自己的 `FERMATA_SHM_DIR`；禁止 `rm -rf /dev/shm/*`。
* 只在自己的 `exp/*` 分支提交；`main` 由维护者合并。

---

## 三、提交前自检（每次 push 之前）

```bash
export CUDA_VISIBLE_DEVICES=""
grep -rnI --exclude-dir=.git -E "<维护者给出的敏感词正则>" .   # 必须 0 行
find . -path ./.git -prune -o -type f -size +2M -print            # 必须为空
pytest -q && python -m fermata.audit.static_compliance --no-write  # 全绿、0 违规
```

权重、轨迹、`*.h5`、`*.pkl`、`*.pt`、`*.safetensors`、日志、视频一律不进 Git（`.gitignore` 已拦截）。
