# 从 RoboTwin 2.0 / RoboDojo 提炼的冲 SOTA 实战技巧

> 以下 5 条技巧都在 RoboTwin 2.0（双臂 Aloha-AgileX）与 RoboDojo（双 ARX-X5）上反复验证过，迁移到单臂 Franka
> LIBERO 时，注意每条下面的“单臂改造点”。

---

## 技巧 1 — 两阶段极速评测引擎（约 10 倍提速）

**Stage 1：S1 黄金缓存（全量只跑一次）**

* 对评测集（以及 Train / Dev 集）的每一局只跑一次纯 System 1（ACT，`disable_adapter()`），落盘为只读缓存：
  * 每局成败、总步数；
  * 执行过的动作块（`controls.h5`）；
  * 每个候选切点（监视器触发点、固定间隔点）的 VLM 内生隐状态（`h_first` / `h_mean` / `h_std_norm`）
    与动作块运动学特征；
  * 每个候选切点的 `sim.get_state().flatten()` 快照（以及 blake2b 摘要，供 6-check 使用）。
* PI 头必须在 `rolling_noise_scope(episode_key, 0, replan_idx)` 下生成，保证缓存可逐比特复现。

**Stage 2：只重放触发分支**

* 路由器在 S1 黄金缓存上离线判定哪些局、在哪个切点切换到 System 2。**未触发的局直接复用缓存结果，
  耗时 0 秒，并保持 0.0 零漂移**（它们本来就是纯 S1）。
* 触发局（通常约 8%–15%）交给常驻热 Worker 池：`set_state_from_flattened()` 秒级恢复到切点，
  只重放 System 2 + 交接后的 S1 尾段。
* 由于 10 个 lambda 工作点的触发集合是嵌套的（单调包络保证），**单趟 Stage 2 就能同时结算全部 10 个
  Pareto 点**：按 lambda 从小到大合并去重触发集合，每个 `(局, 切点)` 只重放一次。

**单臂改造点**：LIBERO 每局步数短（220–520 步），快照很小，Worker 池可以开得更密（每卡 2–4 个 MuJoCo
进程）；端口一律从 `FERMATA_PORT_BASE` 派生。

---

## 技巧 2 — 单臂 Franka 几何与夹爪专门标定

**切勿照搬双臂 ALOHA 的 `0.205` 夹爪阈值！** 必须在 MuJoCo Franka 上实测标定：

1. **夹爪阈值**：分别统计“空抓闭拢”与“真实持物”两种情况下 `robot0_gripper_qpos` 归一化开度
   （`(g[0]-g[1]) / 0.08`）的分布，取两类间隔中点作为 `holding_norm_min`，写回你分支上的
   `configs/embodiments/franka_libero.yaml::gripper`，并在报告中给出直方图。
2. **工具守卫**（在 `benchmarks/common/libero_mujoco.py::execute_agent_decision` 与
   `fermata/core/executor.py` 中实现或校准）：
   * `grasp_3d` 抓空后微偏重试（±8–12 mm 环形邻域，最多 2 次）；
   * 持物状态下防误张（`set_gripper('open')` 仅在 `place_3d` 末端或显式交接时允许）；
   * 空爪 `place_3d` 拦截（直接返回失败回执，不执行动作）；
   * 面积 `> 35%` 的巨型背景伪掩码过滤（SAM3 常把桌面整片当成目标）。
3. **度量深度**：单臂 URDF FK 锚点 + `Depth Anything V2 Small`（traced）+ 腕部相机
   （`robot0_eye_in_hand`）与 `agentview` 立体，标定逆深度的尺度 / 偏移
   （参考 `fermata/harness/robotwin/metric_depth.py` 的混合规则，把双臂锚点换成单臂）。
4. **Turn-0 预注入**：首轮决策前生成 `[PRE-GROUNDED 3D SCENE]` 场景表
   （参考 `fermata/harness/robotwin/preground_scene.py`）。

---

## 技巧 3 — 全扰动 / 全失败任务零盲区采样 + 负向秒退锚点

* **Round-Robin 先覆盖、再补量**：把 Train 集上的 S1 失败局按 `(任务, 扰动类别)` 分桶，先轮转每个桶各取 1 局，
  直到所有有失败的桶都至少被覆盖一次，再按失败率加权补量。目标：**不存在任何零样本盲区**。
* 每个切点用本地 `Pass@8`（`temperature > 0`）或教师探索生成候选程序，只保留反事实净增益为正的回合
  （`filter_counterfactual_sft_samples`，`R_branch > R_s1_continue`）。
* **负向秒退锚点**：从 S1 **成功**的 Train 局中，在监视器误触发的切点构造 `return_act('direct_keep')`
  样本（零扰动、立即交还 S1）。路由器和 Code LoRA 都要见到这类样本，把正常局误伤率压到 **`<= 0.25%`**。
* 扰动维度必须完整：LIBERO-Pro 5 类，LIBERO-Plus 7 维，任何一类都不能缺。

---

## 技巧 4 — 双入口 2D-DP 联合单调路由器（带冷却顺延与慢漂移捕获）

* **入口 1：Turn-0（`step=0`）隐状态门控**。专门针对开局就会抓错的认知失配（Swap / Language / Task 类扰动）：
  只读冻结主干的 `h_0` 隐状态、多样本流离散度（PI 头，K=3 个 blake2b 种子）与首个动作块运动学。
* **入口 2：Mid-Episode 门控**。针对中途接触卡死：监视器停滞 / 振荡 / 反复抓取触发，外加
  **`0.78 × budget` 慢漂移门控**（进度过了 78% 预算仍未成功，就强制复检一次）。
* **冷却顺延**：首次被路由器拒绝后，进入冷却窗口（`cooldown_steps`），之后再重检，不要一次拒绝就放弃整局。
* **2D-DP 联合单调包络**：5-fold OOF Platt + Isotonic 校准，在 `(tau, eta)` 网格上做精确二维 DP，保证
  对任意 `lambda_a < lambda_b` 都有 `tau(lambda_a) <= tau(lambda_b)` 且 `eta(lambda_a) >= eta(lambda_b)`
  （`fermata/harness/robotwin/router.py::solve_2d_dp_monotone_envelope`，
  `fermata/harness/robodojo/router.py::calibrate_2d_dp_monotone_envelope`）。
* **一致性复核（必须做）**：训练与推理两侧动作块运动学特征的**列顺序必须逐比特一致**。
  做法：对同一个缓存切点，分别用训练管线与在线推理管线提取特征，`np.array_equal` 必须为 True。
  单臂下 `arm1_*` 特征槽恒为 0（不是第一只臂的复制），`arms_count_norm == 0.5`。

---

## 技巧 5 — 只在 Dev 上做 MECE 失分归因，严禁偷看 Eval 调参

* 每轮迭代只在 Dev（LIBERO-Pro `10..14`；LIBERO-Plus 的训练侧不相交种子）上跑，把**每一个**失败局归到且只归到
  一类（MECE），例如：感知定位错 / 深度错 / IK 不可达 / 抓空 / 放置偏 / 交接后 S1 再失败 / 路由误拒 /
  路由误伤 / 预算耗尽 / 其他。
* 每次只改一个原因类，记录改动前后 Dev 指标；改动不能用任务名分支（静态审计会拦）。
* Eval 只在最终冻结后跑**一次**；如果跑完后又修改了任何东西，该次 Eval 结果作废并在报告中如实说明。
