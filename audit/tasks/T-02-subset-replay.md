# T-02 · P0 · subset-replay

## 问题

在原始运行环境中，能否重现 FXN 固定列的历史排序、GC032 的搜索结果和两套五主成分逐孔得分？

## 需要的输入文件

- 版本基准 `4b123c7`。从该提交的独立工作副本读取 `psd_pipeline/output_mednext2/organoids_0701.csv`、`organoids_0703.csv`（FXN，时间列 `Batch`）及 `psd_pipeline/output_gc032/organoids_0701.csv`、`organoids_0703.csv`（GC032，时间取 `Index`，核对 `Day`）。两组孔号列均为 `Well`。测量列为 `export_delta_scores.py` 第 33–35 行的全部 RAW11。
- ATP 列为 `ATP`（RLU）。FXN 取 `psd_pipeline/export_delta_scores.py` 的 `ATP_FXN`，字典键为孔号。GC032 取 `GC032_P5/ATP.xlsx` 的 `Name, ATP`，仅去掉 Name 末尾的下划线和数字得到 `Well_ID`。此文件需在本地补齐或按 T-01 确认来源。
- 分组列 `group` 由 `psd_pipeline/plot_delta_vs_atp_figures.py` 的 `FXN_WELLS` 和 `GC_WELLS` 映射。原始 CSV 不含 ATP 与分组，连接键使用 `cohort, well_id`。
- T-01 的 `well_sources.csv` 和 `input_manifest.csv`。已确认来源的模型包 `model/Kmeans-scatt.pickle` 需含 `kmeans, scaler, raw_to_final`。另需原始依赖版本、历史命令和 `psd_pipeline/output_mednext2/搜索组合排行_k5_FXN_20k.xlsx` 的“全部20000”页（如有）。该排名文件未随基准提交提供。
- 参考 `psd_pipeline/output_mednext2/_export_k5_fixed_log.txt` 与 `_export_k5_log.txt`，按各自运行版本区分。

## 建议执行命令或脚本

确认输入和模型来源后，在独立工作副本执行以下 PowerShell 命令。脚本有顶层导出，避免覆盖已有工作簿。

```powershell
$env:MEDNEXT2_SEARCH_ITER = '20000'
python psd_pipeline/export_delta_scores.py
```

另用本地运行器按 `run_dataset` 第 115–151 行复现搜索并记录每次候选，FXN 固定列导出与重新搜索分开。历史排序须核实原始候选顺序、重复组合和并列规则。保存 fit_eval 输出的未舍入 F、标准化参数、PCA 载荷与权重，再按每队列 sign(Pearson(F, ATP)) 和对照均值生成 RGS。不要以四位小数的工作簿代替全精度输出。

## 期望输出格式

- `search_trials.csv`，列为 `run_id,cohort,seed,trial,feature_names,n_features,pearson_abs,rank,selected`。
- `scores_k5.csv`，列为 `run_id,cohort,well_id,group,F,sign,RGS,ATP`。
- `score_metrics.csv`，列为 `run_id,cohort,score_type,n,r,p,rho,p_spearman`。
- `fit_manifest.json`，键为 `run_id,commit,versions,input_hashes,model_hash,feature_order,fit_wells,means,scales,pca_mean,components,weights,rank_policy`。

## 验收标准

- 每次自动搜索按实际尝试保留 20000 行，seed 42。FXN 固定列导出没有新试次，历史重放单列 run_id。候选维数从数据计算，记录常量列与选中列，不能预设 GC032 最终一定为 16 列。
- 每个定版运行 FXN 32 孔、GC032 36 孔，各队列唯一且对照均值非零。每个得分版本均从同一份 scores_k5.csv 分队列重算 Pearson 双侧 r/p 与 Spearman，保留原始符号，记录与日志和四位小数表的逐孔比较。无原始排行时标记 replay_only。

## 交付边界

只产出结果文件，不改论文正文。逐孔结果、模型和运行记录仅保存在本地独立结果目录，不随任务单上传。保留输入原件。
