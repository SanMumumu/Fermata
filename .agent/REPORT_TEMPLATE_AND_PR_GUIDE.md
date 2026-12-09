# 论文级交付模板与分支提交规范

> 最终报告是唯一需要交付的内容；中间结果（预检、冒烟、迭代记录）只留在数据目录和审计 JSON 中。

## 一、交付文件清单

| 文件 | 内容 |
| :--- | :--- |
| `reports/LIBERO_PRO_OFFICIAL.md` 或 `reports/LIBERO_PLUS_OFFICIAL.md` | 主报告（结构见下文第二节） |
| `reports/audit_gate0_and_overlap.json` | 从数据目录 `meta/` 复制：Gate 0（`max_abs_diff == 0.0`）、隔离核验、6-check（全部 `== 0`）、静态审计结果、底座文件与 sha256 |
| `reports/data_manifest_summary.json` | 每个数据目录的 `MANIFEST.json` 摘要（`num_files`、`total_bytes`、`updated_utc`、`verify` 结果），供云同步核对 |
| `reports/tables/*.csv` | 每张表对应的原始 CSV（逐局配对结果，可复算所有统计量） |
| `reports/failure_cases.md` | 20 例失败归因表（视频本身不进 Git，只写相对路径与 sha256） |

## 二、主报告结构

1. **设置**：基准、Track、底座（HF 仓库 + revision + 文件 + sha256）、初态 / 种子划分、`configs/default_hyperparams.yaml` 的 sha256。
2. **主表**：纯 S1 vs Fermata（推荐 lambda）的成功率，按套件 / 扰动类别分列。
3. **配对显著性**：
   * 精确 2×2 配对列联表：

     | | Fermata 成功 | Fermata 失败 |
     | :--- | :--- | :--- |
     | **S1 成功** | `a` | `b`（误伤） |
     | **S1 失败** | `c`（救回） | `d` |

   * 双侧 Exact McNemar 检验：`p = min(1, 2 * BinomCDF(min(b, c); b + c, 0.5))`；
   * 10,000 次 Paired Bootstrap（按局重采样、固定随机种子）给出成功率差的 95% CI。
4. **10 点 lambda Success–Latency Pareto 表**：每个 lambda 的成功率、平均控制步数、平均墙钟时间、触发率、误伤率。
   单调包络保证触发集合嵌套，表中必须体现这一点。
5. **逐扰动维度明细**（LIBERO-Pro 5 类 / LIBERO-Plus 7 维）：S1、Fermata、净增益、救回数、误伤数。
6. **System 2 原语调用分布**：`ground / inspect_wrist / compute / move_pose / grasp_3d / place_3d / set_gripper / handoff`
   的调用次数、成功率与平均耗时。
7. **单臂交接对比**：`table_repaired` 规范归位与半空直接交接（`direct_keep`）的成功率 / 耗时对比结论。
8. **20 例失败归因表**：局 id、扰动类别、MECE 原因类、触发入口（Turn-0 / Mid-Episode）、简述、视频相对路径。
9. **协议声明**：Eval 只跑了一次；Eval 数据未用于训练 / 路由 / 调参；6-check 全部为 0。

## 三、统计代码约定

* 一律从逐局配对 CSV 计算，不得手填；脚本放在 `scripts/`（通用、无任务名），并在报告中写出调用命令。
* McNemar 使用精确二项检验，不用卡方近似；Bootstrap 固定 `seed=0`，重采样单位是“局”。

## 四、分支与提交规范

* LIBERO-Pro：分支 `exp/libero-pro`；LIBERO-Plus：分支 `exp/libero-plus`。**不要直接推 `main`，不要强推，不要打任何 Git Tag。**
* 只提交：`reports/`、通用脚本 / 补丁（`scripts/`、`benchmarks/`、`fermata/`）、对应单测（`tests/`）。
  不提交权重、轨迹、`*.h5` / `*.pkl` / `*.pt` / `*.safetensors`、日志、视频。
* 通用补丁不得包含任务名分支、私人路径、主机名、端口或密钥；提交前必须跑完：

  ```bash
  export CUDA_VISIBLE_DEVICES=""
  pytest -q && python -m fermata.audit.static_compliance --no-write
  find . -path ./.git -prune -o -type f -size +2M -print   # 必须为空
  ```

* 提交信息格式：`exp(libero-pro): ...` / `exp(libero-plus): ...`；需要合并回 `main` 的通用修复单独开 PR，
  标题以 `fix:` / `feat:` 开头，并附回归单测。

## 五、正式开源前清理 `.agent/`

实验结果回收、相关补丁合并完成后，由维护者执行：

```bash
scripts/strip_agent_dir_for_release.sh          # 预览将删除的内容
scripts/strip_agent_dir_for_release.sh --apply  # 执行 git rm -r .agent 并删除该脚本自身
git commit -m "chore: strip internal .agent playbooks before public release"
```
