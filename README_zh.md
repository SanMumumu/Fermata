# Fermata：单模型双模式视觉运动控制与智能体恢复

[English](README.md) | **简体中文**

**一个主干，两种模式，零基准专属调参。**

Fermata 把一个已发布的视觉-语言-动作（VLA）主干（`StarVLA-QwenOFT`、`StarVLA-QwenPI` 或
`Wall-OSS-Qwen3.5-MoT`）改造成一个双模式策略，可在两种模式之间切换：

* **System 1（`ACT` 模式）**：输出主干原生的连续动作块，同时*禁用*仅作用于 VLM 的外科式 LoRA
  适配器（`disable_adapter()`）。**Gate 0** 检查输出与原始发布权重的漂移严格为 `0.0`。
* **System 2（`AGENT` 模式）**：*同一*主干*启用* `code_lora`（以及可选的本体感知 `contact_lora`），
  在确定性分层记忆 $h_t = [S_t; F_t; R_t]$（$K=3$）下驱动零特权、纯 RGB 的 3D 工具 Harness。

何时切换由按本体归一化的公开运动学监视器和一个经过概率校准、**可证明单调**的内生路由器共同决定。
如同乐谱中的延长记号（fermata），策略会先“驻留”：暂停原生控制、推理并恢复，然后从中断处无缝继续。

```mermaid
flowchart LR
    O["公开 RGB + 语言 + 本体感知"] --> A["System 1 ACT 模式 (disable_adapter: 0.0 漂移)"]
    A -->|动作块| S["仿真器 / 机器人 (EmbodimentConfig YAML)"]
    S --> M["通用 19D 监视器 (仅公开 qpos / EE)"]
    M -->|内生 h_q + 运动学| R{"单调内生路由器 (Platt+Isotonic + 2D-DP 包络)"}
    R -->|继续| A
    R -->|切换| G["System 2 AGENT 模式 (同一主干 + Code LoRA)"]
    G -->|工具调用 + K=3 记忆| H["纯 RGB 3D 工具 Harness (度量深度、3D 场景表、4-Hook 守卫)"]
    H -->|归位 / direct_keep 交接| A
```

---

## 核心机制

| 机制 | 位置 | 说明 |
| :--- | :--- | :--- |
| **纯 RGB 几何校准度量深度** | `fermata/harness/{robotwin,robodojo}/metric_depth.py` | 把 Depth-Anything-V2 输出的相对逆深度换算为度量深度。尺度与偏移由公开 FK 锚点、沿极线匹配的头部-腕部双目，以及动态桌面 RANSAC / 平面扫描求得，从不读取仿真深度缓冲。 |
| **首轮预注入 3D 场景表** | `fermata/harness/{robotwin,robodojo}/preground_scene.py` | 在智能体首次决策前（Turn-0）从指令中抽取名词短语，用 SAM3 定位并提升到 3D，生成 `[PRE-GROUNDED 3D SCENE]` 场景表注入提示词。 |
| **4-Hook 闭环守卫与归位交接** | `fermata/harness/robotwin/{tool_bank,executor,handoff}.py`、`fermata/harness/robodojo/{primitives,handoff}.py` | 四个 Hook：抓取开口自检重试、批量 IK 邻域搜索、占用臂守卫与空闲夹爪卫生、零扰动 `direct_keep`。恢复完成后，通过规范归位姿态或 `direct_keep` 把控制交还 System 1。 |
| **2D-DP 单调内生路由器** | `fermata/harness/robotwin/router.py`、`fermata/harness/robodojo/router.py`、`fermata/core/router.py` | 采用 5 折 Platt + Isotonic 校准头。在 $(\tau, \eta)$ 上做精确二维动态规划，在 OOF 伤害与干预预算约束下，对任意 $\lambda_a < \lambda_b$ 保证 $\tau(\lambda_a) \le \tau(\lambda_b)$ 且 $\eta(\lambda_a) \ge \eta(\lambda_b)$。 |
| **ARX-X5 双入口路由** | `fermata/harness/robodojo/{router,dual_server}.py` | **入口 1（Turn-0 认知门）**：读取冻结 `h_0`、多样本流离散度与初始动作块运动学。**入口 2（中途停滞门）**：读取 19D 运动学、触发原因，以及经 URDFSphereFK 掩码的外部场景运动。 |
| **blake2b 滚动噪声** | `fermata/harness/robodojo/rolling_noise.py` | 由 `blake2b(task, episode_seed, replan_idx)` 派生逐步的 63 位确定性种子，使用独立的 `torch.Generator` 采样，不触碰全局 RNG，因此并发服务下保持比特级一致。 |

---

## 统一架构

**RoboTwin 2.0**、**RoboDojo**、**LIBERO**、**LIBERO-Pro**、**LIBERO-Plus** 之间的差异只存在于
`configs/embodiments/` 下的硬件与传感器 I/O YAML 中。所有基准共享同一核心引擎和同一份锁定超参
（`configs/default_hyperparams.yaml`）。

| 层 | 位置 | 职责 |
| :--- | :--- | :--- |
| **锁定共享超参** | `configs/default_hyperparams.yaml` | 所有基准共用的一组全局超参（`K=3`、`zoom=1.8x`、`rank=32/alpha=64`、`beta_kl=0.02` 等） |
| **纯硬件本体配置** | `configs/embodiments/*.yaml` | 自由度、关节名、公开相机、工作空间、夹爪归一化、规范 `home_qpos` 与 `${CHECKPOINT_DIR}` 主干绑定。加载时会拒绝任何调参键或逐任务键。 |
| **零漂移主干适配器** | `fermata/backbones/` | StarVLA-QwenOFT / StarVLA-QwenPI / Wall-OSS-Qwen3.5-MoT |
| **规范工具与 LiteHarness** | `fermata/core/` | `ground`、`inspect_wrist`、`compute`、`move_pose`、`grasp_3d`、`place_3d`、`set_gripper`、`handoff`，以及各类守卫 |
| **3D 工具 Harness** | `fermata/harness/` | 基础层、`ext`、`lite`、`robotwin`（Aloha-AgileX 全量纯 RGB Harness）、`robodojo`（双 ARX-X5 + Wall-OSS 双模式服务） |
| **统一运行时入口** | `fermata/runtime.py` | `libero_unified_policy`、`robotwin_unified_policy`、`robodojo_unified_policy` |
| **静态合规审计** | `fermata/audit/static_compliance.py` | 纯 CPU 的 AST 扫描器，检查特权仿真真值读取与逐任务 / 逐基准硬编码 |

---

## 安装与快速开始

```bash
git clone https://github.com/SanMumumu/Fermata.git && cd Fermata
cp envs/env.example.sh envs/env.sh && $EDITOR envs/env.sh && source envs/env.sh

conda env create -f envs/policy.yml && conda activate fermata-policy
git clone https://github.com/starVLA/starVLA "$STARVLA_ROOT" && pip install -e "$STARVLA_ROOT"
pip install -e ".[policy,dev]"
```

主环境变量为 `FERMATA_ROOT`（默认为仓库根目录）。为了向下兼容，每个 `FERMATA_*` 变量都会回退读取
旧的 `RUA_*` 写法，例如 `RUA_ROOT`。

## 纯 CPU 自检（Gate 0 与静态 AST 合规）

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
pytest tests -v
python -m fermata.audit.static_compliance --no-write     # 或：fermata-audit --no-write
```

审计器从只读协议清单（`$DATA_DIR/protocols/dev.json` 与
`$FERMATA_VAULT_DIR/configs/robodojo_42tasks_inventory.json`）动态加载 50 个 RoboTwin 2.0 任务和
42 个 RoboDojo 任务（共 92 个）。随后检查部署策略路径（`core`、`backbones`、`adapters`、`harness`、
`monitor`、`server`、`training`、`runtime`）中硬编码的基准任务名为 **0**、特权仿真真值读取为 **0**。

`fermata/sim/` 与 `fermata/libero/{benchmark,evaluation,state_forking}/` 下的离线评测 / 数据生成
代码不在上述检查范围内，报告会单独列出这部分文件。它们用仿真器自带的成功判据给已完成的 rollout
打分，这正是基准评测的标准做法。

## 运行基准

* **LIBERO-Pro / LIBERO-Plus**：所有 runner、监视器、执行器与路由特征都显式绑定单臂 `franka_libero`
  构型（7 维关节 + 1 个夹爪开度），不会回退到双臂构型。评测底座锁定在 `configs/libero_checkpoints.yaml`：
  * LIBERO-Pro：主测底座仅限 `StarVLA/Qwen3-VL-OFT-LIBERO-4in1`（`--track main`）；可选跨动作头消融
    `StarVLA/Qwen3-VL-PI-LIBERO-4in1`（`--track pi_ablation`，挂载 blake2b 滚动噪声）。**严禁**使用
    `VLAct_Qwen3PI_Libero_Plus_Finetune`，启动器会直接拒绝。
  * LIBERO-Plus：Track A（冲榜主底座）为 `StarVLA/VLAct_Qwen3PI_Libero_Plus_Finetune` + blake2b 滚动噪声；
    Track B（同构 Zero-Shot 对照）为 `StarVLA/Qwen3-VL-OFT-LIBERO-4in1`。
  * 通过 `scripts/run_libero_pro.sh` / `scripts/run_libero_plus.sh` 启动：各自使用独立的 `PYTHONPATH`
    与 `LIBERO_CONFIG_PATH`，无需对有缺陷的 `LIBERO-plus` 执行 `pip install -e .`，两个同名 `libero`
    包也不会互相覆盖。
* **RoboTwin 2.0**：`python -m benchmarks.robotwin.run_closed_loop ...`（默认 `--harness-version lite`；
  `full` 为实验选项，需要接入感知服务，并使用按 full 协议训练的策略）
* **RoboDojo**：`python -m benchmarks.robodojo.serve_perception --port 22200` 与
  `python -m benchmarks.robodojo.serve_policy --port 21400 --checkpoint ... --adapter ... --router-pkl ...`

完整命令见 [README.md](README.md)。仓库不包含任何权重、数据集、轨迹、日志或二进制产物。

## 许可证

[MIT](LICENSE)
