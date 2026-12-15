# T-05 · P2 · grouped-validation

## 问题

在有真实供者或批次映射时，把筛选、拟合与定向全部限制在训练折内可得到哪些折外分数？

## 需要的输入文件

- 版本基准 `4b123c7`。从该提交的独立工作副本读取 `psd_pipeline/output_mednext2/organoids_0701.csv`、`organoids_0703.csv`（FXN，时间列 `Batch`）及 `psd_pipeline/output_gc032/organoids_0701.csv`、`organoids_0703.csv`（GC032，时间取 `Index`，核对 `Day`）。两组孔号列均为 `Well`。测量列为 `export_delta_scores.py` 第 33–35 行的全部 RAW11。
- ATP 列为 `ATP`（RLU）。FXN 取 `psd_pipeline/export_delta_scores.py` 的 `ATP_FXN`，字典键为孔号。GC032 取 `GC032_P5/ATP.xlsx` 的 `Name, ATP`，仅去掉 Name 末尾的下划线和数字得到 `Well_ID`。此文件需在本地补齐或按 T-01 确认来源。
- 分组列 `group` 由 `psd_pipeline/plot_delta_vs_atp_figures.py` 的 `FXN_WELLS` 和 `GC_WELLS` 映射。原始 CSV 不含 ATP 与分组，连接键使用 `cohort, well_id`。
- 使用 T-01 的 `well_sources.csv`。另需本地 `inputs/splits.csv`，字段 `cohort,well_id,donor_id,batch_id,outer_fold`。须有经核实的分组来源，不能以孔号首字母替代供者。
- 如使用 `model/Kmeans-scatt.pickle`，需要拟合样本清单 `inputs/cluster_fit.csv`，字段 `cohort,well_id,donor_id,batch_id`，以核对每个外层测试组是否参与聚类。

## 建议执行命令或脚本

建议在本地单独编写 `grouped_validation.py`，参照 `step7_pca_atp_v2_stratified/modeling.py` 的 leave_one_patient_out_cv 分离训练和测试，改用真实独立单位并预先指定折。按队列在每个训练折内建立特征字典、过滤低变异列、筛选子集、拟合标准化与 PCA、确定方向。若要比较多种参数或搜索策略，限训练数据内层选择。聚类模型须来自独立来源或仅在训练折拟合。测试折只做变换和打分，保存后再连接 ATP。

## 期望输出格式

- `oof_scores.csv`，列为 `run_id,cohort,well_id,group,outer_fold,F,sign_train,RGS,ATP,status`。
- `fold_manifest.csv`，列为 `run_id,cohort,outer_fold,n_train,n_test,unit,overlap_n,feature_names,n_pc,sign_train,fit_hash,status`。
- `oof_metrics.csv`，列为 `run_id,cohort,outer_fold,score_type,n,r,p,rho,coverage,status`。

## 验收标准

- 每个可评价孔恰有一次外层预测。FXN 32 孔、GC032 36 孔逐孔登记，未评孔给出原因，训练与测试的指定独立单位交集为零。无可靠映射或分组数不足时只提交可行性状态，不用随机孔替代。
- 从同一份 oof_scores.csv 分队列重算统计，记录各折覆盖率与评分尺度。RGS 仅在预先指定的训练对照均值非零时输出。单孔折或常量向量的折内相关填 NA，禁止把单孔相关取平均。

## 交付边界

只产出结果文件，不改论文正文。逐孔结果、模型和运行记录仅保存在本地独立结果目录，不随任务单上传。保留输入原件。
