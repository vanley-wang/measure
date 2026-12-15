# T-04 · P1 · frozen-transfer

## 问题

仅使用 FXN 确定五主成分评分规则后，原样应用到 GC032 的逐孔输出和统计量是多少？

## 需要的输入文件

- 版本基准 `4b123c7`。从该提交的独立工作副本读取 `psd_pipeline/output_mednext2/organoids_0701.csv`、`organoids_0703.csv`（FXN，时间列 `Batch`）及 `psd_pipeline/output_gc032/organoids_0701.csv`、`organoids_0703.csv`（GC032，时间取 `Index`，核对 `Day`）。两组孔号列均为 `Well`。测量列为 `export_delta_scores.py` 第 33–35 行的全部 RAW11。
- ATP 列为 `ATP`（RLU）。FXN 取 `psd_pipeline/export_delta_scores.py` 的 `ATP_FXN`，字典键为孔号。GC032 取 `GC032_P5/ATP.xlsx` 的 `Name, ATP`，仅去掉 Name 末尾的下划线和数字得到 `Well_ID`。此文件需在本地补齐或按 T-01 确认来源。
- 分组列 `group` 由 `psd_pipeline/plot_delta_vs_atp_figures.py` 的 `FXN_WELLS` 和 `GC_WELLS` 映射。原始 CSV 不含 ATP 与分组，连接键使用 `cohort, well_id`。
- T-01 的 `well_sources.csv` 和 T-02 的 `fit_manifest.json`。仅使用 FXN 的 16 列顺序、标准化参数、PCA 均值及载荷、归一化权重和 FXN 方向。聚类使用经核实的 `model/Kmeans-scatt.pickle`。
- 需要已核实的开发和评价样本归属表，建议本地路径 `inputs/splits.csv`，字段 `cohort,well_id,donor_id,batch_id,split`。

## 建议执行命令或脚本

建议在本地单独编写 `evaluate_frozen_k5.py`，以 `psd_pipeline/export_delta_scores.py` 的 label_organoids、delta_table 和 fit_eval 为计算依据，避免直接导入触发顶层导出。加载 FXN 拟合参数，仅 transform GC032。禁止在目标队列重筛特征或重新定向。先保存逐孔 F 和输入摘要，再按预先指定对照孔归一化并连接 ATP。现有 `psd_pipeline/gc032_transfer_eval.py` 第 24 行为四主成分配置，仅供流程参考。

## 期望输出格式

- `frozen_gc032_scores.csv`，列为 `run_id,well_id,group,F,sign_train,RGS,ATP,model_sha256`。
- `frozen_gc032_metrics.csv`，列为 `run_id,score_type,n,r,p,rho,p_spearman,fit_cohort,eval_cohort,split_status`。
- `transfer_steps.csv`，列为 `run_id,stage,fit_cohort,feature_order_hash,atp_access,predictions_hash`。

## 验收标准

- FXN 开发清单 32 孔，GC032 36 个唯一目标孔，固定 16 列与 5 个主成分，记录缺失或常量特征的处理。GC032 不参与拟合、筛选与方向选择，原始有符号 F 为主输出，RGS 单列说明对照来源。
- 从同一份 frozen_gc032_scores.csv 分别重算 F 和 RGS 对 ATP 的相关。记录样本和批次交集、既往数据用途，未知项标为 unknown。若已有数据曾用于开发，标为 retrospective_transfer。

## 交付边界

只产出结果文件，不改论文正文。逐孔结果、模型和运行记录仅保存在本地独立结果目录，不随任务单上传。保留输入原件。
