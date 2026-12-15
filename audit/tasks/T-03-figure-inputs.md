# T-03 · P1 · figure-inputs

## 问题

哪份逐孔工作簿和运行记录可以复现指定的联合用药散点图与组级 RGS 面板？

## 需要的输入文件

- `psd_pipeline/output_mednext2/MedNext_FXN2023_每孔得分_修正配方搜索最优.xlsx` 与 `psd_pipeline/output_gc032/GC032_每孔得分_修正配方搜索最优.xlsx`。两份均需提供历史副本或 T-02 的重放输出，脚本先读 FXN。工作表“每孔得分”中孔号列为 `Well_ID`，ATP 列为 `ATP`，评分列为 `F得分`。
- 分组列 `Group` 由 `psd_pipeline/plot_delta_vs_atp_figures.py` 第 162–169、184–192 行的孔位映射生成。对照组分别为 `Control (N/C)` 和 `NC`。
- 本地对照图建议放在 `inputs/reference_gc032.png`，另需生成时间和运行标识。表格核对可使用 T-02 的 `scores_k5.csv`，字段 `run_id,cohort,well_id,group,F,sign,RGS,ATP`。

## 建议执行命令或脚本

在含两份工作簿的独立工作副本中运行 `python psd_pipeline/plot_delta_vs_atp_figures.py`。用独立记录器按 load_scores、make_figure、panel_bars 的顺序输出数据，分别标记工作簿四位小数版和 T-02 未舍入版。先核对分组覆盖率，再按队列计算方向与对照归一化。横轴 RGS，纵轴 ATP / 10⁷。右图由同一份逐孔表汇总均值与 SEM。另存工作簿、脚本、图像的 SHA-256。

## 期望输出格式

- `plot_wells.csv`，列为 `run_id,cohort,well_id,group,F,sign,RGS,ATP,ATP_1e7`。
- `plot_stats.csv`，列为 `run_id,cohort,n,r,p,rho,source_sha256`。
- `plot_groups.csv`，列为 `run_id,cohort,group,n,RGS_mean,RGS_sd,RGS_sem,ATP_relative_pct,ATP_sem_pct`。
- `fig_gc032_deltaF_vs_ATP.png` 与 `figure_manifest.csv`，清单列为 `run_id,input_sha256,script_sha256,image_sha256,reference_status`。

## 验收标准

- 每版本 32 和 36 个唯一孔，GC032 六组各 6 孔。无遗漏分组，方向及归一化分母非零，对照组 RGS 均值为 1。
- 从同一份 plot_wells.csv 重算每队列相关与各组统计。核对散点数、组序、误差棒定义、回归标注和对照图。缺少历史图源时标为 regenerated_only。不得把 paper_figures/fig7_temporal_ablation.pdf 当作散点图。

## 交付边界

只产出结果文件，不改论文正文。逐孔结果、模型和运行记录仅保存在本地独立结果目录，不随任务单上传。保留输入原件。
