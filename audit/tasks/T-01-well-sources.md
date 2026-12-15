# T-01 · P0 · well-sources

## 问题

GC032 的原始 ATP 文件、逐孔记录和两次测量能否按孔一一对应，并与 FXN 一起形成可追溯的输入清单？

## 需要的输入文件

- 版本基准 `4b123c7`。从该提交的独立工作副本读取 `psd_pipeline/output_mednext2/organoids_0701.csv`、`organoids_0703.csv`（FXN，时间列 `Batch`）及 `psd_pipeline/output_gc032/organoids_0701.csv`、`organoids_0703.csv`（GC032，时间取 `Index`，核对 `Day`）。两组孔号列均为 `Well`。测量列为 `export_delta_scores.py` 第 33–35 行的全部 RAW11。
- ATP 列为 `ATP`（RLU）。FXN 取 `psd_pipeline/export_delta_scores.py` 的 `ATP_FXN`，字典键为孔号。GC032 取 `GC032_P5/ATP.xlsx` 的 `Name, ATP`，仅去掉 Name 末尾的下划线和数字得到 `Well_ID`。此文件需在本地补齐或按 T-01 确认来源。
- 分组列 `group` 由 `psd_pipeline/plot_delta_vs_atp_figures.py` 的 `FXN_WELLS` 和 `GC_WELLS` 映射。原始 CSV 不含 ATP 与分组，连接键使用 `cohort, well_id`。
- 对照来源为 `Data/FXN_2023_new（GC）/ATP.xlsx` 的 Sheet1 第 A、H 列 `Name, ATP`，以及 `论文数据整理.md` 第 232–267、297–336 行的 `孔, 组别, F 得分, ATP (RLU)`。关联批次与采集日需要本地记录，建议格式 `inputs/acquisition.csv`，列为 `cohort, plate_id, well_id, acquisition_date, day, batch_id, atp_source`。

## 建议执行命令或脚本

建议在本地另写只读核对脚本 `check_well_sources.py`（非仓库已有命令），用 openpyxl 读工作簿，用 pandas 先检查原始 Name 及规范孔号重复，再对 ATP 和孔清单作全外连接。先把每个时间点内的类器官行聚合为孔清单。按原始采集记录核对 0701/0703 编码，参考 `psd_pipeline/gc032_stepA_measure.py` 第 16–22、93 行。不得仅按文件名或孔名推定样本来源。

## 期望输出格式

- `well_sources.csv`，列为 `cohort,well_id,group,plate_id,batch_id,day3_count,day5_count,ATP,atp_reference,atp_match,source_status`。
- `input_manifest.csv`，列为 `cohort,relative_path,sha256,row_count,source_version,status`。

## 验收标准

- FXN 32 孔，GC032 36 孔，各队列孔号唯一，两天都有记录。FXN 各组 14/6/6/6，GC032 六组各 6。ATP 无缺失且一孔一值。
- 从同一份 well_sources.csv 汇总各组数和匹配数，报告未匹配、重复及排除项。两份 GC ATP 表逐孔比较，单独记录来源核实状态。若原始文件或日期记录未取得，保留 unknown，不以 Result_Score 替代 F，也不把候选表自动复制到脚本路径。

## 交付边界

只产出结果文件，不改论文正文。逐孔结果、模型和运行记录仅保存在本地独立结果目录，不随任务单上传。保留输入原件。
