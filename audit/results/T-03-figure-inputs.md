# T-03 结果 · figure-inputs

## 1. 任务编号

| 项目 | 内容 |
|---|---|
| 任务编号 | T-03 |
| 名称 | figure-inputs |
| 优先级 | P1 |
| 版本基准 | `4b123c7`（独立工作副本，detached worktree，位于本地结果目录 `wt_4b123c7/`，未改动任何受跟踪文件） |
| 执行日期 | 2026-12-17 |
| 问题 | 哪份逐孔工作簿和运行记录可以复现指定的联合用药散点图与组级 RGS 面板？ |

执行环境：Windows Server 2022（10.0.20348），Python 3.10.15（miniforge），numpy 1.26.4，pandas 2.3.3，scipy 1.10.1，matplotlib 3.10.9，Pillow 12.3.0。

**结论**：可以复现，而且是逐字节复现。用 2026-10-11 的两份历史工作簿运行 `psd_pipeline/plot_delta_vs_atp_figures.py`，生成的联合用药图（GC032）和阿可拉定图（FXN）与主目录中的历史 PNG 的 SHA-256 完全相同。用 T-02 重生成的两份工作簿运行，结果相同。历史运行没有留下日志，生成时间只能由文件修改时间确定为 2026-10-11 02:09，软件版本由 PNG 内嵌元数据确定为 Matplotlib 3.10.9。

## 2. 输入文件校验

路径相对基准提交 `4b123c7` 的工作副本。SHA-256 取自实际读取的文件；文本文件在工作副本中为 CRLF，故同时列出 git blob。

| 文件 | 相对路径 | SHA-256(前16位) | git blob | 行数/记录数 | 唯一性 | 缺失 |
|---|---|---|---|---|---|---|
| FXN 历史工作簿（未跟踪） | psd_pipeline/output_mednext2/MedNext_FXN2023_每孔得分_修正配方搜索最优.xlsx | e20dc78739cc06fb | 未跟踪 | “每孔得分”页 32 孔 | Well_ID 无重复；F得分保留 4 位小数 | 无 |
| GC032 历史工作簿（未跟踪） | psd_pipeline/output_gc032/GC032_每孔得分_修正配方搜索最优.xlsx | d530c25a869ce82c | 未跟踪 | “每孔得分”页 36 孔 | Well_ID 无重复；F得分保留 4 位小数 | 无 |
| FXN 重生成工作簿（T-02） | 本地 results/T-02/regenerated/ 下同名文件 | 62583ac34eea10dc | 不适用 | 32 孔 | 孔号无重复；单元格与历史工作簿最大差为 0（T-02） | 无 |
| GC032 重生成工作簿（T-02） | 本地 results/T-02/regenerated/ 下同名文件 | 0759c2664224d740 | 不适用 | 36 孔 | 同上 | 无 |
| 未舍入逐孔得分（T-02） | 本地 results/T-02/scores_k5.csv | 05f4558cbf95bab0 | 不适用 | 168 行；本任务用其中两个 run_id | 每个run_id内孔号无重复 | 无 |
| 绘图脚本 | psd_pipeline/plot_delta_vs_atp_figures.py | cb5ce19aa16efcc2 | 07d3e42c | 208 行；FXN_WELLS 在第 163–169 行，GC_WELLS 在第 185–192 行 | — | 无 |
| 历史 GC032 图（未跟踪） | psd_pipeline/output_gc032/fig_gc032_deltaF_vs_ATP.png | 7da62536712d1ac3 | 未跟踪 | 6614×2690 像素 | — | 无运行日志 |
| 历史 FXN 图（未跟踪） | psd_pipeline/output_mednext2/fig_icaritin_deltaF_vs_ATP.png | cd3d63db6fc0f24b | 未跟踪 | 6615×2690 像素 | — | 无运行日志 |
| 本地对照图 | inputs/reference_gc032.png | — | — | — | — | **缺失** |

补充说明：

- 两份历史工作簿来自主目录中 2026-10-11 的本地未跟踪文件，按原样复制到本地目录后读取，未作任何改动。
- 分组覆盖率：FXN 32 孔全部分到 4 组（14 / 6 / 6 / 6），GC032 36 孔全部分到 6 组（每组 6 孔），未分组孔为 0。
- `paper_figures/fig7_temporal_ablation.pdf` 存在于基准提交中，是时序消融图，与本题的散点图无关，未使用。

## 3. 执行命令

工作目录为本地结果目录 `E:/student/Private/student13/Measure_audit_local_20261217`（下文记作 `LOCAL`）；`WT` 为 `LOCAL/wt_4b123c7`。

```bash
# 1) 在隔离副本中运行绘图脚本, 历史工作簿与 T-02 重生成工作簿各一次
cd "$LOCAL/results/T-03/scratch_hist"   # 另一次为 scratch_regen
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python psd_pipeline/plot_delta_vs_atp_figures.py > "$LOCAL/logs/T-03/plot_scratch_hist.log" 2>&1
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python psd_pipeline/plot_delta_vs_atp_figures.py > "$LOCAL/logs/T-03/plot_scratch_regen.log" 2>&1

# 2) 记录器: 调用真实的 make_figure, 并记录 panel_scatter / panel_bars 实际收到的数值
cd "$LOCAL"
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python scripts/T-03/record_figure_inputs.py "$LOCAL/wt_4b123c7" "$LOCAL" > logs/T-03/record_figure_inputs.log 2>&1

# 3) 只读 plot_wells.csv 重算
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python scripts/verify-T-03/recompute.py "$LOCAL" > logs/T-03/verify_recompute.log 2>&1
```

两个隔离副本（`scratch_hist`、`scratch_regen`）各含绘图脚本和两份工作簿，位于本地结果目录内，不触及工作副本和主目录。记录器按 `load_scores`、分组映射、`make_figure`、`panel_bars` 的顺序取数，对六个版本各出一行记录：历史工作簿版、T-02 重生成工作簿版、T-02 未舍入版，各含 FXN 与 GC032。

## 4. 关键数字

r 为横轴 RGS 与纵轴 ATP / 10⁷ 的 Pearson 相关，p 为 `scipy.stats.pearsonr` 的双侧 p。r 的 95% CI 用 Fisher z 变换，ρ 的 95% CI 用百分位自助法（10000 次，`np.random.RandomState(42)`）。历史工作簿版与重生成工作簿版的数值完全相同，下表合并列出。

| 版本 | 队列 | n | r | p | r 95% CI | ρ | ρ 95% CI | 方向 | 对照归一化分母 |
|---|---|---|---|---|---|---|---|---|---|
| 工作簿（4 位小数） | FXN | 32 | **+0.9300** | 1.42e-14 | [+0.8602, +0.9656] | **+0.9075** | [+0.8581, +0.9495] | +1 | 0.9281 |
| 工作簿（4 位小数） | GC032 | 36 | **+0.8303** | 3.77e-10 | [+0.6900, +0.9105] | **+0.8759** | [+0.7905, +0.9359] | +1 | 1.5128 |
| 未舍入 | FXN | 32 | +0.9300（0.929956） | 1.42e-14 | [+0.8602, +0.9656] | +0.9075 | [+0.8581, +0.9495] | +1 | 0.9281 |
| 未舍入 | GC032 | 36 | +0.8303（0.830285） | 3.77e-10 | [+0.6900, +0.9105] | +0.8759 | [+0.7905, +0.9359] | +1 | 1.5128 |

图上要素的核对结果（工作簿版，GC032 联合用药图）：

| 要素 | 定义（脚本） | 核对值 |
|---|---|---|
| 散点数 | 属于 6 个组的全部孔 | 36 个点，未分组 0 |
| 组序与图例 | NC、5-FU、Gem+5FU、Gem+Cis、Gem+Ox、5FU+Ox | 与脚本一致 |
| 误差棒 | 各组均值的标准误（SEM） | 柱高与误差棒由同一份逐孔表汇总 |
| 回归标注 | Pearson r 与 P；p < 0.001 时显示 “P < 0.001” | “Pearson r = 0.830 / P < 0.001” |
| 拟合线 | OLS 直线加 95% 置信带 | 由同一组散点计算 |
| 对照孔 RGS 均值 | NC 组 | 1.000 |
| 纵轴 | ATP / 10⁷ RLU | 左轴为相对活力（NC = 100%） |

分组统计（每组均值 ± SEM；ATP 相对值以对照均值为 100%）：

| 队列 | 组 | n | RGS | ATP 相对值 (%) |
|---|---|---|---|---|
| FXN | Control (N/C) | 14 | 1.000 ± 0.144 | 100.00 ± 5.96 |
| FXN | 20 μM | 6 | −0.138 ± 0.158 | 42.80 ± 2.51 |
| FXN | 40 μM | 6 | −0.955 ± 0.133 | 2.72 ± 0.40 |
| FXN | 80 μM | 6 | −1.241 ± 0.174 | 2.05 ± 0.46 |
| GC032 | NC | 6 | 1.000 ± 0.102 | 100.00 ± 4.74 |
| GC032 | 5-FU | 6 | 0.165 ± 0.088 | 12.22 ± 1.47 |
| GC032 | Gem+5FU | 6 | −0.542 ± 0.104 | 0.14 ± 0.04 |
| GC032 | Gem+Cis | 6 | −0.629 ± 0.056 | 0.10 ± 0.03 |
| GC032 | Gem+Ox | 6 | −0.426 ± 0.110 | 0.09 ± 0.02 |
| GC032 | 5FU+Ox | 6 | 0.432 ± 0.106 | 21.47 ± 2.36 |

图像比对：

| 图像 | SHA-256(前16位) | 与历史图的比较 |
|---|---|---|
| 重生成 GC032 图（历史工作簿） | 7da62536712d1ac3 | 尺寸相同，像素完全一致，通道最大差 0 |
| 重生成 GC032 图（重生成工作簿） | 7da62536712d1ac3 | 与历史图逐字节相同 |
| 重生成 FXN 图（两种工作簿） | cd3d63db6fc0f24b | 与历史图逐字节相同 |
| 未舍入版 GC032 图 | e94c49d492cb146c | 99.99% 像素一致 |
| 未舍入版 FXN 图 | 8feccb0b861c6be4 | 99.98% 像素一致 |

## 5. 生成文件路径

逐孔结果和运行记录只保存在本地结果目录，未提交到仓库。仓库内只新增本文件。

| 文件（相对 `LOCAL/`） | 内容 |
|---|---|
| results/T-03/plot_wells.csv | 204 行，列为 `run_id,cohort,well_id,group,F,sign,RGS,ATP,ATP_1e7` |
| results/T-03/plot_stats.csv | 6 行，列为 `run_id,cohort,n,r,p,rho,source_sha256`，另附 `r_ci_lo,r_ci_hi,p_spearman,rho_ci_lo,rho_ci_hi` |
| results/T-03/plot_groups.csv | 30 行，列为 `run_id,cohort,group,n,RGS_mean,RGS_sd,RGS_sem,ATP_relative_pct,ATP_sem_pct` |
| results/T-03/fig_gc032_deltaF_vs_ATP.png | 重生成的联合用药图，6614×2690 像素，与历史图逐字节相同 |
| results/T-03/figure_manifest.csv | 6 行，列为 `run_id,input_sha256,script_sha256,image_sha256,reference_status`，另附两个像素比较列 |
| results/T-03/figures/*.png | 六个版本各自的图 |
| results/T-03/scratch_hist/、scratch_regen/ | 两个隔离副本及脚本输出 |
| results/T-03/summary.json | 版本、输入哈希、核对值、图像比对 |
| scripts/T-03/record_figure_inputs.py、scripts/verify-T-03/recompute.py | 记录器与独立复算脚本 |
| logs/T-03/ | 四份运行日志 |
| audit/results/T-03-figure-inputs.md | 本文件 |

## 6. 异常项

1. **横轴方向由 ATP 决定。** 脚本先计算同一批孔的 F 与 ATP 的 Pearson 相关，取其符号作为方向，再按对照均值归一。因此图上的 “Relative Growth Score” 用到了 ATP，不是独立于 ATP 的得分。两份工作簿的符号都是 +1，本次没有发生翻转。
2. **历史图没有运行记录。** 生成时间只能由文件修改时间确定为 2026-10-11 02:09，软件版本由 PNG 元数据确定为 Matplotlib 3.10.9；字体版本和当时的命令行没有记录，记为 unknown。
3. **没有指定的对照图。** `inputs/reference_gc032.png` 不存在。比对对象是主目录中的历史 PNG（未跟踪，2026-10-11 02:09）。它是否就是论文采用的版本，记为 unknown。四个工作簿版图像与它逐字节一致，所以没有标为 regenerated_only。
4. **工作簿的 F 只有 4 位小数。** 与 T-02 的未舍入得分相比，RGS 最大相差 5.2e-5，r 在小数点后第 6 位才有差别（FXN 为 0.929953 对 0.929956）。
5. **FXN 工作簿的文件名与内容不符。** 文件名含“搜索最优”，但内容是 16 个固定列的版本，没有经过 20k 搜索（T-02 已核对）。
6. **相关是在归一化之后计算的。** 标注的 r 是 RGS 与 ATP / 10⁷ 的相关，由于只是乘以常数，它与 F 同 ATP 的相关只差一个符号。
7. 记录器在首次成功运行前改过三次（两个常量没有载入、一处括号位置写错），这些都在产生任何输出之前，不影响结果。

## 7. 验收标准核对

| 要求 | 状态 | 依据 |
|---|---|---|
| 每版本 32 和 36 个唯一孔，GC032 六组各 6 孔 | 满足 | 六个版本均为 32 / 36 孔，孔号唯一，分组 6×6 |
| 无遗漏分组 | 满足 | 未分组孔 0 |
| 方向及归一化分母非零 | 满足 | 方向 +1，分母 0.9281 和 1.5128 |
| 对照组 RGS 均值为 1 | 满足 | 六个版本的对照组均值均为 1.000 |
| 从同一份 plot_wells.csv 重算每队列相关与各组统计 | 满足 | 六个版本的相关系数差不超过 2.2e-16，分组统计差不超过 4.4e-16 |
| 核对散点数、组序、误差棒定义、回归标注 | 满足 | 见第 4 节 |
| 核对对照图，缺少历史图源时标为 regenerated_only | 部分 | 历史图存在且逐字节一致；没有指定的对照图，论文采用版本 unknown |
| 不把 fig7_temporal_ablation.pdf 当作散点图 | 满足 | 未使用 |
| 只产出结果文件，不改论文正文，逐孔结果不上传 | 满足 | 仓库内只新增本文件 |
