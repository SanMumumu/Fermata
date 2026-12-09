# `.agent/` — Fermata 冲 SOTA 作战目录（LIBERO-Pro / LIBERO-Plus）

> [!IMPORTANT]
> 本目录用于把整份文件直接交给 Coding Agent（Claude Code / Agy，`auto` 或 `bypass` 模式）执行。
> 实验结果回收后、正式开源前，执行 `scripts/strip_agent_dir_for_release.sh --apply` 一键移除。
> 本目录**严禁**写入任何私人服务器 IP、用户名、代理端口或密钥。

| 文件 | 用途 |
| :--- | :--- |
| `README.md` | 总作战地图、闭环流程、同机多人隔离规范（本文件） |
| `PROMPT_LIBERO_PRO.md` | LIBERO-Pro 端到端完整 Prompt（整份复制粘贴） |
| `PROMPT_LIBERO_PLUS.md` | LIBERO-Plus 端到端完整 Prompt（整份复制粘贴） |
| `DATA_COLLECTION_AND_SYNC.md` | 数据采集、保存格式、MANIFEST 与云同步规范 |
| `CHECKPOINT_AND_PROTOCOL_SPEC.md` | 底座下载、协议红线、一次性预检 |
| `SOTA_PLAYBOOK_FROM_ROBOTWIN.md` | 从 RoboTwin / RoboDojo 提炼的实战技巧 |
| `REPORT_TEMPLATE_AND_PR_GUIDE.md` | 最终报告模板、统计检验口径、分支与 PR 规范 |

**交付原则：中途不汇报、不交冒烟结果，只交最终报告。** 预检和各阶段中间结果只写进数据目录与审计 JSON，
最终报告中引用即可。

---

## 一、闭环流程

```mermaid
flowchart LR
    P["一次性预检（自动，结果写审计 JSON）"] --> S1["Stage 1：S1 黄金缓存"]
    S1 --> COV["全任务 / 全扰动失败覆盖采样（数据全量落盘）"]
    COV --> TR["Code LoRA：反事实过滤 SFT -> RFT -> KL-GRPO"]
    TR --> RT["双入口 2D-DP 单调路由器"]
    RT --> DEV["Dev MECE 诊断迭代"]
    DEV -->|迭代| COV
    DEV --> EVAL["官方盲测单趟出表 -> 最终报告"]
```

1. **一次性预检**：Gate 0 零漂移、checkout 隔离（`scripts/run_libero_*.sh check`）、6-check 初态隔离。
   全部自动执行，不单独汇报；任何一项失败就停下来修，不要带病开跑。
2. **Stage 1 黄金缓存**：全量只跑一次纯 S1，落盘到 `s1_cache/`。Train 侧的 S1 成功率同时就是环境与动作契约的健康检查，
   不需要额外跑冒烟。
3. **失败覆盖采样**：Round-Robin 覆盖每个“有失败的任务 × 扰动类别”，**全部 rollout（含失败）都落盘**到 `branches/`。
4. **训练**：`fermata/core/trainer_code_lora.py`，超参锁定在 `configs/default_hyperparams.yaml`。
5. **路由器**：`fermata/core/router.py` + `fermata/harness/robotwin/router.py`（2D-DP 联合单调包络），
   参考 `fermata/harness/robodojo/router.py` 的双入口结构。
6. **出表**：只在官方盲测集上跑一次，按 `REPORT_TEMPLATE_AND_PR_GUIDE.md` 交付。

---

## 二、同服务器多人并行隔离规范

两个基准共用同一台多卡服务器时，所有资源都通过环境变量隔离。`scripts/run_libero_pro.sh` /
`scripts/run_libero_plus.sh` 已内置下列默认值（均可被环境变量覆盖）。

| 资源 | LIBERO-Pro | LIBERO-Plus |
| :--- | :--- | :--- |
| GPU | `CUDA_VISIBLE_DEVICES=0,1,2,3`（上半区） | `CUDA_VISIBLE_DEVICES=4,5,6,7`（下半区） |
| 端口段 | `FERMATA_PORT_BASE=21100` | `FERMATA_PORT_BASE=22100` |
| 共享内存 | `FERMATA_SHM_DIR=/dev/shm/fermata_pro` | `FERMATA_SHM_DIR=/dev/shm/fermata_plus` |
| LIBERO 配置 | `LIBERO_CONFIG_PATH=$FERMATA_WORK_DIR/configs/libero_pro` | `LIBERO_CONFIG_PATH=$FERMATA_WORK_DIR/configs/libero_plus` |
| LIBERO 源码 | `LIBERO_PRO_ROOT=<LIBERO-PRO checkout>` | `LIBERO_PLUS_ROOT=<LIBERO-plus checkout>` |
| 数据 | `FERMATA_DATA_ROOT=$FERMATA_WORK_DIR/data_collect`（写 `libero_pro/`） | `FERMATA_DATA_ROOT=$FERMATA_WORK_DIR/data_collect`（写 `libero_plus/`） |
| 输出 | `RUN_DIR=$FERMATA_WORK_DIR/runs/libero_pro` | `RUN_DIR=$FERMATA_WORK_DIR/runs/libero_plus` |
| Git 分支 | `exp/libero-pro` | `exp/libero-plus` |

每个基准各用一个独立工作副本（`FERMATA_WORK_DIR`）：

```bash
# LIBERO-Pro
export FERMATA_WORK_DIR=$HOME/work/fermata_pro && git clone https://github.com/SanMumumu/Fermata.git "$FERMATA_WORK_DIR"
export CUDA_VISIBLE_DEVICES=0,1,2,3 FERMATA_PORT_BASE=21100 FERMATA_SHM_DIR=/dev/shm/fermata_pro
export LIBERO_CONFIG_PATH=$FERMATA_WORK_DIR/configs/libero_pro RUN_DIR=$FERMATA_WORK_DIR/runs/libero_pro
export FERMATA_DATA_ROOT=$FERMATA_WORK_DIR/data_collect

# LIBERO-Plus
export FERMATA_WORK_DIR=$HOME/work/fermata_plus && git clone https://github.com/SanMumumu/Fermata.git "$FERMATA_WORK_DIR"
export CUDA_VISIBLE_DEVICES=4,5,6,7 FERMATA_PORT_BASE=22100 FERMATA_SHM_DIR=/dev/shm/fermata_plus
export LIBERO_CONFIG_PATH=$FERMATA_WORK_DIR/configs/libero_plus RUN_DIR=$FERMATA_WORK_DIR/runs/libero_plus
export FERMATA_DATA_ROOT=$FERMATA_WORK_DIR/data_collect
```

防撞车铁律：

* **永远不要**对 LIBERO-PRO 或 LIBERO-plus 执行 `pip install -e .`；只通过 `PYTHONPATH` + `LIBERO_CONFIG_PATH` 隔离。
* 绝不越界占用对方的 GPU 半区；常驻服务端口一律取 `FERMATA_PORT_BASE + offset`。
* 只清理自己的 `FERMATA_SHM_DIR`；禁止 `rm -rf /dev/shm/*`。
* 只在自己的 `exp/*` 分支提交；`main` 由维护者合并。

---

## 三、提交前自检

```bash
export CUDA_VISIBLE_DEVICES=""
grep -rnI --exclude-dir=.git -E "<维护者给出的敏感词正则>" .   # 必须 0 行
find . -path ./.git -prune -o -type f -size +2M -print            # 必须为空
pytest -q && python -m fermata.audit.static_compliance --no-write  # 全绿、0 违规
```
