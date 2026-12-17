# T-05 结果 · grouped-validation

## 1. 任务编号

| 项目 | 内容 |
|---|---|
| 任务编号 | T-05 |
| 名称 | grouped-validation |
| 优先级 | P2 |
| 版本基准 | `4b123c7`（独立工作副本，detached worktree，位于本地结果目录 `wt_4b123c7/`，未改动任何受跟踪文件） |
| 执行日期 | 2026-12-17 |
| 问题 | 在有真实供者或批次映射时，把筛选、拟合与定向全部限制在训练折内可得到哪些折外分数？ |

执行环境：Windows Server 2022（10.0.20348），Python 3.10.15（miniforge），pandas 2.3.3。

**结论**：本任务的前提不成立，只提交可行性状态。在基准提交的工作副本中没有找到任何经核实的逐孔供者或培养批次映射，`inputs/splits.csv` 和 `inputs/cluster_fit.csv` 都不存在。因此没有划分任何折，没有拟合任何模型，也没有折外分数。全部 68 个孔已逐孔登记，状态均为未评价。按任务单要求，没有用孔号首字母、孔板行或随机分组代替供者。

## 2. 输入文件校验

路径相对基准提交 `4b123c7` 的工作副本。SHA-256 取自实际读取的文件；文本文件在工作副本中为 CRLF，故同时列出 git blob。

| 文件 | 相对路径 | SHA-256(前16位) | git blob | 行数/记录数 | 唯一性 | 缺失 |
|---|---|---|---|---|---|---|
| 逐孔来源表（T-01 产物） | 本地 results/T-01/well_sources.csv | 29ae92af938fac37 | 不适用 | 68 行 | 队列加孔号唯一；FXN 32、GC032 36 | 无 |
| 旧版交叉验证脚本（只读函数定义） | step7_pca_atp_v2_stratified/modeling.py | e2f4c80e66f98824 | 5596793 | `leave_one_patient_out_cv` 在第 586–689 行 | — | 无 |
| 导出脚本（未运行，仅核对列定义） | psd_pipeline/export_delta_scores.py | 09efc7c4e2e58960 | aad11b6b | 213 行 | — | 无 |
| 供者/批次归属表 | inputs/splits.csv | — | — | 0 行 | — | **缺失** |
| 聚类模型拟合样本清单 | inputs/cluster_fit.csv | — | — | 0 行 | — | **缺失** |

补充说明：四个类器官表、两份 ATP 表和分组映射已在 T-01 至 T-04 中核对（FXN 32 孔、GC032 36 孔，两天齐全，ATP 无缺失），本任务没有重新读取，因为缺少分组映射时它们无法用于分折。

## 3. 执行命令

工作目录为本地结果目录 `E:/student/Private/student13/Measure_audit_local_20261217`（下文记作 `LOCAL`）；`WT` 为 `LOCAL/wt_4b123c7`。

```bash
cd "$LOCAL"
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python scripts/T-05/grouped_validation.py "$LOCAL/wt_4b123c7" "$LOCAL" > logs/T-05/grouped_validation.log 2>&1
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python scripts/verify-T-05/check_registration.py "$LOCAL" > logs/T-05/verify_check_registration.log 2>&1
```

`grouped_validation.py` 先检索分组来源，并把每项来源的结论写入 `source_search.csv`。只有找到可用映射时才会进入分折；本次检索到 13 项来源，可用 0 项，脚本随即只登记孔并写出可行性状态，没有执行任何拟合。

## 4. 关键数字

| 项目 | 数值 |
|---|---|
| run_id | `T05_grouped_cv` |
| 可行性 | infeasible_no_verified_grouping |
| 检索的来源数 / 可用数 | 13 / 0 |
| 外层折数 | 0 |
| 有折外预测的孔 | 0 |
| 已登记的孔 | 68（FXN 32，GC032 36） |
| FXN 各组孔数 | 14 / 6 / 6 / 6 |
| GC032 各组孔数 | 6 / 6 / 6 / 6 / 6 / 6 |
| r、p、ρ、置信区间 | 未计算 |
| 各折覆盖率、评分尺度 | 未计算 |

检索结果：

| 来源 | 结论 |
|---|---|
| inputs/splits.csv | 不存在 |
| inputs/cluster_fit.csv | 不存在，冻结聚类模型的拟合样本无法核对 |
| FXN 类器官表的 `Batch` 列 | 取值只有 FXN_0701 和 FXN_0703，是时点编码 |
| GC032 类器官表的 `Index` 列 | 以孔号开头，其后是时点编码和对象编号 |
| `modeling.py` 的 `leave_one_patient_out_cv` | 用孔号首字母作“患者”，即孔板的行，不是供者 |
| 初稿待修改/_thesis_full.txt 第 2724 行 | 保留一条待确认事项：两个队列是否来自同一患者来源 |
| reports/毕业论文占位符补写方案.md 第 90 行 | 一句拟写入论文的表述，没有逐孔映射或依据 |
| 论文数据整理.md、执行手册.md | 出现的“批次”指两个时点的数据批次，与培养批次无关 |
| 步骤方案.md、Readme.md、两份 PPT 汇报文档 | 没有供者或批次信息 |

## 5. 生成文件路径

逐孔登记只保存在本地结果目录，未提交到仓库。仓库内只新增本文件。

| 文件（相对 `LOCAL/`） | 内容 |
|---|---|
| results/T-05/source_search.csv | 14 行（含表头），每项来源是否存在、结论、能否用于分组 |
| results/T-05/oof_scores.csv | 69 行（含表头），列为 `run_id,cohort,well_id,group,outer_fold,F,sign_train,RGS,ATP,status`；F、RGS、outer_fold 全部为空 |
| results/T-05/fold_manifest.csv | 只有表头，0 个折 |
| results/T-05/oof_metrics.csv | 只有表头，0 行 |
| results/T-05/feasibility.json | 可行性结论、所需材料和未执行事项 |
| scripts/T-05/grouped_validation.py、scripts/verify-T-05/check_registration.py | 登记脚本与独立核对脚本 |
| logs/T-05/ | 两份运行日志 |
| audit/results/T-05-grouped-validation.md | 本文件 |

## 6. 异常项

1. **没有供者或培养批次映射。** 两个队列的孔各自来自几位供者、几个培养批次，在工作副本中没有任何记录可查。T-01 已记录两队列的板号均为 unknown。
2. **旧脚本用孔板行代替患者。** `step7_pca_atp_v2_stratified/modeling.py` 第 586–689 行的 `leave_one_patient_out_cv` 把孔号首字母（A–H）当作患者来划分训练和测试。这个首字母是孔板上的行，与药物分组部分重合（例如 NC 组全在 F 行）。如果用它做交叉验证，得到的“留一患者”结果不能当作按供者分组验证的证据。
3. **两个队列之间的关系未确认。** 论文初稿仍保留“阿可拉定 32 孔和联合化疗 36 孔是否来自同一患者来源”的待确认事项。写作建议稿中“来自不同患者的类器官培养批次”一句是拟写入的表述，目前没有依据。
4. **聚类模型的拟合样本清单缺失。** 即使补上供者映射，也还需要 `inputs/cluster_fit.csv` 才能确认每个外层测试组没有参与聚类模型的拟合。
5. 要完成本任务，需要补齐三样材料：逐孔的供者或培养批次原始记录；`inputs/splits.csv`（字段 `cohort,well_id,donor_id,batch_id,outer_fold`）；`inputs/cluster_fit.csv`。

## 7. 验收标准核对

| 要求 | 状态 | 依据 |
|---|---|---|
| FXN 32 孔、GC032 36 孔逐孔登记，未评孔给出原因 | 满足 | 68 行，与 T-01 的孔表一致，状态均为 not_evaluated |
| 每个可评价孔恰有一次外层预测 | 不适用 | 可评价孔为 0 |
| 训练与测试的指定独立单位交集为零 | 不适用 | 没有划分折 |
| 无可靠映射时只提交可行性状态，不用随机孔替代 | 满足 | 未拟合、未分组 |
| 从同一份 oof_scores.csv 重算统计，记录覆盖率与评分尺度 | 不适用 | 得分全为空 |
| RGS 仅在训练对照均值非零时输出 | 不适用 | 未输出 RGS |
| 独立核对 | 满足 | 核对脚本确认 68 行、孔表一致、F 与 RGS 全空、折数为 0 |
| 只产出结果文件，不改论文正文，逐孔结果不上传 | 满足 | 仓库内只新增本文件 |
