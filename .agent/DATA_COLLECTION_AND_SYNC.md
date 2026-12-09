# 数据采集、保存与云同步规范

> [!IMPORTANT]
> 采集到的数据是本项目最贵的资产，后续会统一云同步、跨基准复用。**只增不删、原地不改、每个目录都带 MANIFEST。**
> 数据一律不进 Git。

## 一、目录布局（与 `fermata/core/data_renderer.py` 的 vault 读取格式一致）

所有数据写在 `$FERMATA_DATA_ROOT` 下（默认 `$FERMATA_WORK_DIR/data_collect`）。两个基准各占一个顶层目录，互不交叉：

```text
$FERMATA_DATA_ROOT/
  libero_pro/<track>/                 # track: main | pi_ablation
  libero_plus/<track>/                # track: A | B
    MANIFEST.json                     # scripts/build_data_manifest.py 生成，云同步校验依据
    meta/
      run_card.json                   # 底座 hf_repo / revision / 文件 sha256、git commit、超参 sha256、split 定义
      audit_gate0_and_overlap.json    # 预检与 6-check 结果
    s1_cache/{train,dev,eval}/        # Stage 1 黄金缓存
      episodes.jsonl                  # 每局一行：episode_id, task, init_state, seed, perturbation, s1_success, steps
      <episode_id>/
        controls.h5                   # 已执行的 S1 动作（逐步）
        cutpoints.npz                 # 候选切点：step, h_first, h_mean, h_std_norm, chunk_kin_8, monitor_feat_19
        snapshots.npz                 # 候选切点的 sim.get_state().flatten()（float64）
    branches/<branch_id>/             # 每个反事实分支 / 采样 rollout 一个目录（vault 格式）
      result.json                     # official_success, source_s1_success, instruction, episode_id, cut_step,
                                      # branch_name, split, seed, perturbation, controls_used, wall_time_s
      rounds.json                     # 每轮：round, calls, receipts, reasoning, memory_note, robot_state, remaining_controls
      controls.h5                     # 本分支实际执行的全部控制量
      round_000/agentview_image.png   # 每轮决策时的公开相机图（与 rounds.json 对齐）
      round_000/robot0_eye_in_hand_image.png
    datasets/                         # 由 branches 派生，可随时重建（同步但不是原始数据）
      sft_v<日期>.jsonl  grpo_groups_v<日期>.jsonl  router_feats_v<日期>.npz
    videos/                           # 仅最终报告引用的坏例视频（mp4）
```

命名规则：

* `episode_id = <suite>__t<task_idx:02d>__i<init_state:02d>__s<seed>`（例如 `libero_spatial__t03__i17__s7`）。
  这里用任务索引而不是任务名，避免任务名出现在代码中。
* `branch_id = <episode_id>__cut<step:04d>__<branch_name>__k<sample_idx:02d>`。
* 每个分支目录先写 `<branch_id>.partial/`，写完后 `os.replace` 重命名为正式目录，**保证目录要么完整、要么不存在**。

## 二、什么必须保存（全部保存，不要只留“成功”的）

| 数据 | 为什么要留 |
| :--- | :--- |
| S1 黄金缓存的全部局（成功 + 失败） | 未触发局 0 秒复用；路由器负样本与误伤率估计都依赖成功局 |
| 每个候选切点的隐状态 + 运动学特征 + 快照 | 路由器训练与 Stage 2 秒级重放 |
| 全部分支 rollout（含失败、解析错误、被守卫拒绝的回合） | 失败样本是 GRPO 组内对比和 MECE 归因的原料，丢掉就无法复现 |
| `direct_keep` 秒退负样本 | 控制正常局误伤率（`<= 0.25%`） |
| 教师 / `Pass@8` 的全部候选（不止最优） | GRPO 需要同一切点下的成组样本 |
| 生成每份数据的命令、git commit、底座 sha256 | 写进 `meta/run_card.json`，保证可复现 |

不要保存：原始高帧率全程视频（只保留决策轮的 PNG）、`/dev/shm` 中间文件、模型权重副本。

## 三、写入纪律

1. **只增不删、原地不改**：发现坏数据时，在 `meta/quarantine.jsonl` 记录 `branch_id` 与原因，不要删除目录。
2. **按 split 分开写**：Eval（LIBERO-Pro `0..9`、LIBERO-Plus 官方实例）只允许写进 `s1_cache/eval/` 和最终评测分支，
   **绝不**进入 `datasets/`。`datasets/` 的构建脚本必须读取 `result.json["split"]` 并断言其为 `train`（或 `dev`，仅用于诊断）。
3. **每完成一个阶段就打一次 MANIFEST**（一般一天至少一次）：

   ```bash
   python scripts/build_data_manifest.py build  "$FERMATA_DATA_ROOT/libero_pro/main"
   python scripts/build_data_manifest.py verify "$FERMATA_DATA_ROOT/libero_pro/main"
   ```

   `build` 发现之前记录过的文件消失时会直接报错（防误删）；`verify` 会逐文件重算 sha256。
4. 磁盘剩余空间低于 15% 时先停采，不要靠删数据腾空间。

## 四、云同步

维护者会指定远端；在拿到远端之前，数据只要按上面的布局写好、MANIFEST 能通过 `verify` 即可。同步时只用“只增不删”模式，
同步后在远端再 `verify` 一次：

```bash
# 示例（rclone，<remote> 由维护者提供；不要使用会删除远端文件的 sync 模式）
rclone copy "$FERMATA_DATA_ROOT/libero_pro/main" "<remote>:fermata-data/libero_pro/main" --checksum --transfers 8
```

远端路径与本地 `$FERMATA_DATA_ROOT` 下的相对路径保持一致，两个基准互不覆盖。
