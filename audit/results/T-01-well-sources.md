# T-01 结果 · well-sources

## 1. 任务编号

- 任务编号：T-01；名称：well-sources；优先级：P0。
- 版本基准：提交 `4b123c7`（独立工作副本 WT = `E:/student/Private/student13/Measure_audit_local_20261217/wt_4b123c7`，detached，执行前后 `git status --short` 均为空）。
- 执行日期：2026-12-17（同日经独立复核后修正三处表述并重跑本地脚本，修正内容见异常项 12）。
- 执行环境：Windows Server 2022 Standard 10.0.20348（Windows-10-10.0.20348-SP0）；Python 3.10.15（miniforge）；numpy 1.26.4、pandas 2.3.3、scipy 1.10.1、scikit-learn 1.7.2、openpyxl 3.1.5、statsmodels 0.14.6、matplotlib 3.10.9；Shell 为 Git Bash。
- 执行性质：只读核对。未运行任何仓库脚本（`export_delta_scores.py`、`plot_delta_vs_atp_figures.py` 有顶层导出副作用，仅用 `ast` 解析源码取字典，未 import）；未复制候选 ATP 表；未以 `Result_Score` 替代 F。主仓库中除本文件外未新建、修改或删除任何文件。
- 路径约定：WT 为上述工作副本；MAIN 为主仓库 `E:/student/Private/student13/Measure_copy`（仅从中读取未跟踪/被忽略的文件与目录清单）；LOCAL = `E:/student/Private/student13/Measure_audit_local_20261217`。

## 2. 输入文件校验

行数口径：本文件中的所有「行数」（含第 5 节本地产物）一律按逐行拆分计数（Python `bytes.splitlines()`，回车、换行均作换行，末尾没有换行符的最后一行也计入）；这与按换行符计数（`wc -l`）的差别只在末尾无换行符的文件上出现。ATP_OLD 的行号已按 `atp_comparison_analysis.py` 逐行核对（复核指出原写作 L22–23 有误，已更正为 L25–26）。

哈希以实际读取的文件为准：受跟踪文件读自 WT（文本文件为 CRLF，其 SHA-256 与主目录 LF 版不同；已核对 7 个文本文件把 CRLF 换成 LF 后与主目录文件 SHA-256 相同），同时列出 git blob id。未跟踪/被忽略文件读自 WT 副本（与主仓库原件 SHA-256 相同）或直接读自主仓库 MAIN。

| 文件 | 相对路径 | SHA-256(前16位) | git blob(受跟踪时) | 行数/记录数 | 唯一性 | 缺失 |
|---|---|---|---|---|---|---|
| FXN Day3 类器官测量表 | psd_pipeline/output_mednext2/organoids_0701.csv | da768af84504e27a | 9ff33649026eda3d | 11697 行 × 16 列；32 孔 | Index 唯一（重复 0）；整行重复 0；孔号唯一 32 | RAW11 缺失值 0；所需列齐全；无 |
| FXN Day5 类器官测量表 | psd_pipeline/output_mednext2/organoids_0703.csv | 4b63cd29ac155409 | f99ed304ec1c6c6c | 10305 行 × 16 列；32 孔 | Index 唯一（重复 0）；整行重复 0；孔号唯一 32 | RAW11 缺失值 0；所需列齐全；无 |
| GC032 Day3 类器官测量表 | psd_pipeline/output_gc032/organoids_0701.csv | db46bf753d2bc0b7 | 993b4113caf7635 | 32567 行 × 16 列；36 孔 | Index 唯一（重复 0）；整行重复 0；孔号唯一 36 | RAW11 缺失值 0；所需列齐全；无 |
| GC032 Day5 类器官测量表 | psd_pipeline/output_gc032/organoids_0703.csv | aba0aed0ff26fa13 | 1256dc81012f57c9 | 25428 行 × 16 列；36 孔 | Index 唯一（重复 0）；整行重复 0；孔号唯一 36 | RAW11 缺失值 0；所需列齐全；无 |
| FXN ATP 字典与 RAW11 定义 | psd_pipeline/export_delta_scores.py | 09efc7c4e2e58960 | aad11b6bf83af5d3 | 212 行（RAW11 = L33–35，ATP_FXN = L46–55） | ATP_FXN 32 键，一孔一键 | 无 |
| 分组映射 | psd_pipeline/plot_delta_vs_atp_figures.py | cb5ce19aa16efcc2 | 07d3e42cd4bce655 | 207 行（FXN_WELLS = L163–169，GC_WELLS = L185–192） | 14+6+6+6 = 32 孔、6×6 = 36 孔，一孔一组 | 无 |
| GC032 时间编码记录 | psd_pipeline/gc032_stepA_measure.py | 011fe651b6fb3128 | 0bd0c46e9f963857 | 134 行（L22 `DAYS`、L93 `Day`） | — | 无 |
| FXN 时间编码记录 | psd_pipeline/mednext2_stepA_measure.py | 907ec05df4e317be | 4ce6ed00991ed806 | 166 行（L26–27 批次映射） | — | 无 |
| GC032 流水线 ATP 表 | GC032_P5/ATP.xlsx | e2554f0ba7d1b5c4 | 未跟踪（.gitignore `*.xlsx`） | Sheet1：36 条 Name/ATP | 原始 Name 重复 0；规范孔号重复 0；ATP 缺失 0、非正值 0 | 无（原始仪器导出文件未取得，见异常项 2） |
| GC032 ATP 对照表 | Data/FXN_2023_new（GC）/ATP.xlsx | fc5583418d3d41d | 31db0e77298314ab | Sheet1：36 条（A 列 Name、H 列 ATP） | 原始 Name 重复 0；规范孔号重复 0；ATP 缺失 0 | 无（该表 F–G 列含 Result_Score，本任务未使用） |
| FXN/GC032 抄录对照表 | 论文数据整理.md | e0ded0047cbfe31d | 2c0207c4557ad4e7 | 352 行；L232–267 解析出 32 行，L297–336 解析出 36 行 | 孔号各自唯一 | 无 |
| 时间编码文档 | 执行手册.md | e58a185412df0963 | 09bb8cbb5f4e8332 | 535 行（L54–62 标注 FXN_0701 = Day3、FXN_0703 = Day5） | — | 无 |
| FXN 得分工作簿（存量，未重算） | psd_pipeline/output_mednext2/MedNext_FXN2023_每孔得分_修正配方搜索最优.xlsx | e20dc78739cc06fb | 未跟踪 | sheet「每孔得分」32 行 | 孔号唯一 32；F、ATP 缺失 0 | 无；与 LOCAL/inputs_historical 备份哈希一致 |
| GC032 得分工作簿（存量，未重算） | psd_pipeline/output_gc032/GC032_每孔得分_修正配方搜索最优.xlsx | d530c25a869ce82c | 未跟踪 | sheet「每孔得分」36 行 | 孔号唯一 36；F、ATP 缺失 0 | 无；与历史备份哈希一致 |
| GC032 Step A 处理日志 | psd_pipeline/output_gc032_stepA.log | e0623d49e484fc16 | 未跟踪（.gitignore `*.log`，仅存于 MAIN） | 102 行（含 GBK 进度字符） | — | 关键行：`[20241101 -> 0701] seg files: 36`、`[Done] 0701: 32567 organoids, 36 wells`；`[20241105 -> 0703] seg files: 36`、`[Done] 0703: 25428 organoids, 36 wells` |
| FXN Step A 处理日志 | psd_pipeline/output_mednext2_stepA.log | cec0f7b3d79aff65 | 未跟踪（.gitignore `*.log`，仅存于 MAIN） | 122 行 | — | 关键行：`[FXN_0701] seg files: 32`、`[Done] FXN_0701: 11697 organoids`；`[FXN_0703] seg files: 32`、`[Done] FXN_0703: 10305 organoids` |
| 候选表（来源未核实，未作来源） | Data/FXN/FXN-ATP.xlsx | 3851b0c88c65f6b7 | 未跟踪（.gitignore `Data/`），读自 MAIN | Sheet1/Sheet2；32 孔带 ATP | — | 工作表（作者 student07，2025-03/04），含「差值/均值」等派生列，非仪器导出 |
| 候选表（来源未核实，未作来源） | Data/GC032/GC032-ATP.xlsx | 1b749a72f0074367 | be099bdda739e9f1 | Sheet1；仅 20 孔带 ATP | — | 缺 16 孔；列头为 20241101 / 20241105 |
| 候选表（来源未核实，未作来源） | MedNext_GC032/ATP.xlsx | 6c5ba181bb4e021f | 未跟踪（.gitignore `*.xlsx`），读自 MAIN | Sheet1；36 孔带 ATP | 规范孔号重复 0 | 2026-10-07 生成 |
| 旧表记录（仅用于敏感性） | psd_pipeline/atp_comparison_analysis.py | 1be291d6534d9bcf | e013c53539749849 | 241 行（`ATP_NEW` = L25，`ATP_OLD` = L26；L22 为 import、L23 为空行、L24 为注释） | — | 无 |

原始 CSV 逐项检查结果（四个文件一致）：所需列（Index、Well、FillID、RAW11、BorderTouch，FXN 另有 Batch，GC032 另有 Day）齐全；RAW11 缺失值 0；整行完全重复 0；Index 重复 0；同一孔内 FillID 重复 0；孔号全部匹配 `[A-H](1–12)`，无空白或大小写异常；`Index` 逐行等于 `Well_时间标签_FillID`（不符 0 行）。

- FXN：`Batch` 在 0701 文件中全部为 `FXN_0701`（11697 行），在 0703 文件中全部为 `FXN_0703`（10305 行），按 `Batch` 末尾判定 Day3/Day5 与文件名一致。
- GC032：`Index` 含 `_0701_` 的 32567 行全部在 0701 文件且 `Day` 全为 D3；含 `_0703_` 的 25428 行全部在 0703 文件且 `Day` 全为 D5；`Index` 与 `Day` 逐行不一致 0 行；同时含两个标签或都不含的 0 行。
- 两天文件之间：Index 交集为 0（FXN、GC032 均如此）；(Well, FillID) 两天撞号 FXN 7658 对、GC032 18669 对，仅作提示（两天是不同时间点，不是重复记录）。
- 每孔类器官记录数：FXN Day3 152–516、Day5 117–544；GC032 Day3 545–1113、Day5 374–986。全部孔两天都有记录。

## 3. 执行命令

以下命令均在 Git Bash 中执行，`WT`、`MAIN`、`LOCAL` 见第 1 节。没有运行任何仓库脚本，没有被覆盖的文件，因此不需要运行前后哈希对比。

1. 建本地目录：
   `mkdir -p "E:/student/Private/student13/Measure_audit_local_20261217/scripts/T-01" "E:/student/Private/student13/Measure_audit_local_20261217/logs/T-01" "E:/student/Private/student13/Measure_audit_local_20261217/results/T-01/inputs" "E:/student/Private/student13/Measure_audit_local_20261217/results/T-01/per_well"`
2. 运行本地只读核对脚本（pandas + openpyxl；共四次运行，前两次因日志编码与正则修正后重跑；第四次为复核修正后重跑——`batch_id` 改为取原始 CSV `Batch` 列的实际取值而非脚本内写死的字符串，并记录 `ATP_NEW`/`ATP_OLD` 行号；以最后一次为准，退出码 0，日志无 Traceback，结尾为 `[Done]`）：
   `cd "E:/student/Private/student13/Measure_audit_local_20261217" && PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python scripts/T-01/check_well_sources.py > logs/T-01/check_well_sources.log 2>&1`
   脚本绝对路径：`E:/student/Private/student13/Measure_audit_local_20261217/scripts/T-01/check_well_sources.py`。作用：校验四个 CSV，取 `ATP_FXN` / `RAW11` / `FXN_WELLS` / `GC_WELLS`，读两份 GC ATP 表与 `论文数据整理.md` 指定行段，生成 well_sources.csv、input_manifest.csv、inputs/acquisition.csv、check_summary.json 及逐孔比较文件，并计算第 4 节统计量。
3. 只读 git 查询：
   `git -C "E:/student/Private/student13/Measure_audit_local_20261217/wt_4b123c7" ls-tree 4b123c7 -- <相对路径>`（取 blob id）；`git -C "E:/student/Private/student13/Measure_copy" check-ignore -v psd_pipeline/output_gc032_stepA.log psd_pipeline/output_mednext2_stepA.log GC032_P5/ATP.xlsx Data/FXN/FXN-ATP.xlsx MedNext_GC032/ATP.xlsx`；`git -C "E:/student/Private/student13/Measure_copy" status --short`；`git -C ".../wt_4b123c7" rev-parse HEAD`（= 4b123c708419f968d2e556f5f56c642e2400155e）与 `status --short`（空）。
4. 采集目录清单（只看目录名与文件名，未读取影像）：
   `ls GC032_P5`、`ls GC032_P5/20241101/{seg,scatt_mat,nii,明场}`、`ls GC032_P5/20241105/{seg,scatt_mat,nii,明场}`、`ls MedNext_FXN_2023/FXN_0701_seg MedNext_FXN_2023/FXN_0703_seg`、`ls "Data/FXN_2023_new（ICC）/FXN_20230701/scatt_mat" "Data/FXN_2023_new（ICC）/FXN_20230703/scatt_mat"`（在 MAIN 下执行）。结果：GC032 两个日期目录各有 36 个 `*.nii.gz` 掩膜（seg 目录另有 1 个 plans.pkl）、36 个 `*_0701_scatt.mat` / `*_0703_scatt.mat`、36 个 nii、明场各 48 个 png；FXN 两个批次各 32 个掩膜、32 个 scatt_mat。scatt_mat 文件名中的日期标签与所在目录一致（GC032 20241101 目录内全部为 `_0701_`，20241105 目录内全部为 `_0703_`）。
5. 文档与日志查阅：`sed -n '225,270p;295,340p' 论文数据整理.md`、`awk 'NR>=228 && NR<=234 ...' 论文数据整理.md`（确认行段）；`cat psd_pipeline/output_gc032_stepA.log | tr '\r' '\n' | grep -v '|.*it\]'` 与同样的命令用于 `output_mednext2_stepA.log`（MAIN 下，取处理记录行）；`grep -rn --include="*.md" -E "2024-?11-?0[15]|2024年11月|2023-?07-?0[13]|..."`（在 WT 中检索采集日期记录，未命中）。
6. 候选 ATP 文件查找与结构查看（只读）：`find . -path ./.git -prune -o \( -iname "*atp*" -o -iname "*rlu*" ... \) -print`；随后用内联 Python（`openpyxl.load_workbook(..., data_only=True)`，设置 `PYTHONUTF8=1 PYTHONIOENCODING=utf-8`）打印 `GC032_P5/ATP.xlsx`、`Data/FXN_2023_new（GC）/ATP.xlsx`、`Data/FXN/FXN-ATP.xlsx`、`Data/GC032/GC032-ATP.xlsx`、`MedNext_GC032/ATP.xlsx` 的工作表名、表头、文档属性和前几行。
7. CRLF/LF 等价性核对：内联 Python 计算 WT 文件把 `\r\n` 换成 `\n` 后的 SHA-256，与 MAIN 同名文件比较（7 个文本文件全部相同）。
8. 复核修正时的重跑与前后对比（在 LOCAL 下执行）：`mkdir -p results/T-01/scratch/before_fix && cp results/T-01/{well_sources.csv,input_manifest.csv,check_summary.json,key_numbers.md} results/T-01/inputs/acquisition.csv results/T-01/scratch/before_fix/`，再按第 2 条重跑脚本，然后用内联 Python 逐列比较修正前后的 well_sources.csv、inputs/acquisition.csv、check_summary.json 与 key_numbers.md。结果：只有 well_sources.csv 的 `source_status` 一列（追加 `batch_id=…` 标记）和 check_summary.json（新增 `batch_id` 节、`fxn_atp_old_table.lines`、1 条异常项）有变化；`ATP`、分组、计数、匹配列、input_manifest.csv 和全部关键数字逐字节不变。

## 4. 关键数字

统计口径：Pearson r 的双侧 p 取 `scipy.stats.pearsonr`；Spearman 取 `scipy.stats.spearmanr` 的 rho 与 p_spearman；r 的 95% CI 用 Fisher z 双侧变换（z ± 1.96/√(n−3) 后取 tanh）；rho 的 95% CI 用百分位 bootstrap（10000 次，`np.random.RandomState(42)`，取 2.5%/97.5% 分位）。ATP 一律取自同一份 LOCAL/results/T-01/well_sources.csv 的 `ATP` 列（FXN = `ATP_FXN` 字典，GC032 = `GC032_P5/ATP.xlsx`），连接键 `cohort, well_id`；「对照/敏感性」行仅替换 ATP 来源，用于说明 ATP 来源对结果的影响。F 取自存量得分工作簿或 `论文数据整理.md` 抄录值，本任务未重算 F（重算属于得分复现任务）。

| 队列 | 得分类型 | ATP 来源 | n | r | p | rho | p_spearman | r 的 95% CI | rho 的 95% CI | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|
| FXN | 修正配方得分工作簿 F得分(存量, 未重算) | well_sources.csv ATP = ATP_FXN 字典 | 32 | +0.9300 | 1.42e-14 | +0.9075 | 7.88e-13 | [+0.8602, +0.9655] | [+0.7939, +0.9540] |  |
| FXN | 论文数据整理.md 抄录 F(232–267 行) | well_sources.csv ATP = ATP_FXN 字典 | 32 | +0.9300 | 1.42e-14 | +0.9075 | 7.88e-13 | [+0.8602, +0.9655] | [+0.7939, +0.9540] |  |
| FXN | 修正配方得分工作簿 F得分(存量, 未重算) | 对照: 论文数据整理.md 抄录 ATP | 32 | +0.9300 | 1.42e-14 | +0.9075 | 7.88e-13 | [+0.8602, +0.9655] | [+0.7939, +0.9540] |  |
| FXN | 修正配方得分工作簿 F得分(存量, 未重算) | 敏感性: atp_comparison_analysis.py 记录的旧表 ATP_OLD | 32 | +0.9078 | 7.58e-13 | +0.9377 | 2.60e-15 | [+0.8180, +0.9544] | [+0.8482, +0.9708] |  |
| FXN | 修正配方得分工作簿 F得分(存量, 未重算) | 敏感性: 候选表 Data/FXN/FXN-ATP.xlsx (来源未核实) | 32 | +0.9078 | 7.58e-13 | +0.9377 | 2.60e-15 | [+0.8180, +0.9544] | [+0.8482, +0.9708] |  |
| GC032 | 修正配方得分工作簿 F得分(存量, 未重算) | well_sources.csv ATP = GC032_P5/ATP.xlsx | 36 | +0.8303 | 3.77e-10 | +0.8759 | 2.65e-12 | [+0.6900, +0.9105] | [+0.7090, +0.9390] |  |
| GC032 | 论文数据整理.md 抄录 F(297–336 行) | well_sources.csv ATP = GC032_P5/ATP.xlsx | 36 | +0.8303 | 3.77e-10 | +0.8759 | 2.65e-12 | [+0.6900, +0.9105] | [+0.7090, +0.9390] |  |
| GC032 | 修正配方得分工作簿 F得分(存量, 未重算) | 对照: Data/FXN_2023_new（GC）/ATP.xlsx ATP | 36 | +0.8303 | 3.77e-10 | +0.8759 | 2.65e-12 | [+0.6900, +0.9105] | [+0.7090, +0.9390] |  |
| GC032 | 修正配方得分工作簿 F得分(存量, 未重算) | 敏感性: 候选表 MedNext_GC032/ATP.xlsx (来源未核实) | 36 | +0.8303 | 3.77e-10 | +0.8759 | 2.65e-12 | [+0.6900, +0.9105] | [+0.7090, +0.9390] |  |

说明：

- 所有数字均适用，没有需要写「不适用」的格子。
- 存量得分工作簿的 F 与 `论文数据整理.md` 抄录的 F 在 4 位小数上逐孔完全一致（FXN 32/32、GC032 36/36，最大绝对差 0.0000）；工作簿的 ATP 列与 well_sources.csv 的 ATP 逐孔一致。因此两行数字相同不是巧合，而是两组输入相同的直接结果。
- FXN 的「旧表 / 候选表」行使 r 由 +0.9300 变为 +0.9078，差异来自 8 个孔的 ATP 取值不同（见异常项 5）。GC032 各来源 36 孔 ATP 全部相同，所以数字不变。
- 组级汇总（全部来自同一份 well_sources.csv）：FXN 32 孔 = Control (N/C) 14 + 20 μM 6 + 40 μM 6 + 80 μM 6；GC032 36 孔 = NC、5-FU、Gem+5FU、Gem+Cis、Gem+Ox、5FU+Ox 各 6。匹配情况：两天均有记录 32/32、36/36；ATP 有值且一孔一值 32/32、36/36；与对照表一致 32/32、36/36；未分组 0；未匹配 0；重复 0；排除项 0。

## 5. 生成文件路径

已提交到分支：

- `audit/results/T-01-well-sources.md`（只有本文件）

仅本地保存（LOCAL = `E:/student/Private/student13/Measure_audit_local_20261217`，含逐孔 ATP 与计数，不上传）。行数按逐行拆分计数（见第 2 节口径说明）；`check_summary.json` 末尾没有换行符，按换行符计数为 1422、按逐行拆分为 1423，这里采用后者，与其它文件的口径一致。

| 相对 LOCAL 的路径 | 行数 | 内容 |
|---|---|---|
| results/T-01/well_sources.csv | 69 | 68 行孔清单（FXN 32 + GC032 36）；任务单规定 11 列在前，其后追加 atp_reference_source、atp_md_论文数据整理、atp_md_match、atp_source 四列；`batch_id` 列 FXN 为 `FXN_0701\|FXN_0703`、GC032 为 `unknown` |
| results/T-01/input_manifest.csv | 20 | 19 个输入文件的哈希、blob、行数、版本、状态、读取位置、与主仓库原件哈希是否相同 |
| results/T-01/inputs/acquisition.csv | 137 | 136 行（68 孔 × 2 天）；任务单建议 7 列在前，其后追加 time_tag、folder_date_hint、organoid_rows、evidence、evidence_status；`batch_id` 列 FXN 两天分别为 `FXN_0701` / `FXN_0703`，GC032 为 `unknown` |
| results/T-01/check_summary.json | 1423 | CSV 检查、分组计数、匹配数、batch_id 取值与依据、FXN 与 GC032 ATP 多来源逐孔比较结果、候选表比较、关键数字、异常项 |
| results/T-01/key_numbers.md | 11 | 第 4 节表格的本地副本 |
| results/T-01/per_well/fxn_atp_compare.csv | 33 | FXN 两来源逐孔 ATP 比较 |
| results/T-01/per_well/gc_atp_compare.csv | 37 | GC032 三来源逐孔 ATP 比较 |
| results/T-01/per_well/candidate_atp_compare.csv | 89 | 流水线 ATP 与候选表逐孔比较 |
| results/T-01/per_well/well_day_counts.csv | 69 | 逐孔两天类器官计数 |
| scripts/T-01/check_well_sources.py | 867 | 本地核对脚本（修正后版本） |
| logs/T-01/check_well_sources.log | 244 | 最后一次运行的输出 |
| results/T-01/scratch/before_fix/（目录，6 个文件） | 69 / 20 / 137 / 1401 / 11 / 240 | 复核修正前的 well_sources.csv、input_manifest.csv、acquisition.csv、check_summary.json、key_numbers.md、运行日志的备份，仅用于修正前后对比 |

## 6. 异常项

1. **plate_id 与 acquisition_date 两个队列均为 unknown；batch_id 仅 GC032 为 unknown。**
   - plate_id：仓库内没有板号记录，两个队列均记 unknown。
   - acquisition_date：没有仪器采集记录或实验记录，两个队列均记 unknown。目录名 `FXN_20230701` / `FXN_20230703`、`GC032_P5/20241101` / `20241105` 只是日期线索，本任务未据此填写采集日期（在 `inputs/acquisition.csv` 中另列为 `folder_date_hint`）。
   - batch_id：FXN 不是 unknown。它取自原始 CSV 的 `Batch` 列实际取值（0701 文件 11697 行全部为 `FXN_0701`，0703 文件 10305 行全部为 `FXN_0703`），所以 well_sources.csv 中 FXN 记为 `FXN_0701|FXN_0703`，`inputs/acquisition.csv` 中 D3 / D5 两行分别记为 `FXN_0701` / `FXN_0703`。GC032 的两个 CSV 没有 `Batch` 列，目录名和处理日志中的 0701 / 0703 标签不作为 batch_id，记 unknown。两个队列的 batch_id 都只是处理流水线中的批次标签，没有仪器采集记录可以核实。
   - 按任务单要求，没有仅凭文件名或孔名推定来源。
2. **原始 ATP 文件未取得。** FXN 的 ATP 只存在于 `export_delta_scores.py` 的 `ATP_FXN` 字典（硬编码），GC032 的 ATP 只存在于未跟踪的 `GC032_P5/ATP.xlsx`（文档属性：创建者 Unknown，2026-10-10 03:51）。仓库中按文件名能找到的三份 ATP 表（`Data/FXN/FXN-ATP.xlsx`、`Data/GC032/GC032-ATP.xlsx`、`MedNext_GC032/ATP.xlsx`）都是带派生列的工作表，不是仪器导出，状态记为 `candidate_unverified`，未作为来源，也未复制到脚本路径。来源核实状态：**未核实（unknown）**。
3. **0701/0703 编码的依据是代码与处理日志，不是采集记录。** GC032：`gc032_stepA_measure.py` L22 把 `20241101→0701`、`20241105→0703`，L93 把 0701 记为 D3、其余记为 D5；处理日志记录 `[20241101 -> 0701]` 生成 32567 个类器官、`[20241105 -> 0703]` 生成 25428 个，与 CSV 行数一致；`GC032_P5/20241101/scatt_mat` 内 36 个文件全部带 `_0701_`，`20241105` 内全部带 `_0703_`，孔清单与 36 孔一致。FXN：`mednext2_stepA_measure.py` L26–27 注释 `0701=Day3, 0703=Day5`，执行手册 L54–62 同样标注，日志记录 `FXN_0701` 11697、`FXN_0703` 10305 个类器官，与 CSV 一致。三处（代码、日志、目录）相互一致，但没有任何一处是原始采集记录，因此「0701 = Day3、0703 = Day5」在本任务中的状态是**记录间一致、未获原始记录证实**。
4. **GC032 两个目录日期相隔 4 天（11-01 → 11-05），FXN 相隔 2 天（07-01 → 07-03）。** 两个队列在代码中同样标为 Day3 → Day5。GC032 的真实时间间隔需要实验记录确认，本任务无法判断；仅提示，不作结论。
5. **FXN「新旧 ATP 表 8 孔差异」复核结果。** 现行 `ATP_FXN` 与 `论文数据整理.md` L232–267 抄录 ATP 逐孔比较：32 孔全部一致，差异 0 孔。`atp_comparison_analysis.py` L26 记录的旧表 `ATP_OLD`（L25 的 `ATP_NEW` 与现行 `ATP_FXN` 逐孔相同）在 8 个孔上与现行表不同：B5、B6、B7、B8、C2、E11、F11、F2（与 `psd_config.py` L71 注释所列 8 孔相同）。候选表 `Data/FXN/FXN-ATP.xlsx` 的 32 孔 ATP 与旧表完全一致（24 孔与现行表相同、8 孔不同）。哪一版是正确的原始读数，仓库内没有仪器记录可以裁定；本任务按任务单以 `ATP_FXN` 为流水线来源，并如实记录这一差异。
6. **GC032 两份 ATP 表逐孔比较。** `GC032_P5/ATP.xlsx` 与 `Data/FXN_2023_new（GC）/ATP.xlsx`（A、H 列）36 孔全部一致，差异 0 孔；与 `论文数据整理.md` L297–336 抄录值也 36 孔全部一致。候选表 `MedNext_GC032/ATP.xlsx` 36 孔同样全部一致；候选表 `Data/GC032/GC032-ATP.xlsx` 只有 20 孔带 ATP（这 20 孔全部一致），缺 C1、C2、C6、C7、C9、C10、D1、D2、D3、E1、E2、E3、F1、F5、F6、F10 共 16 孔。注意该文件目录名为 `Data/FXN_2023_new（GC）`，内容却是 GC032 联合用药 36 孔的表，容易误读。
7. **两份 Step A 处理日志不在版本基准中。** `psd_pipeline/output_gc032_stepA.log` 与 `output_mednext2_stepA.log` 被 `.gitignore`（`*.log`）忽略，只存在于主仓库，WT 中没有；`GC032_P5/ATP.xlsx` 同样未跟踪（`*.xlsx`）。任务单要求从 WT 读取的这几项，实际是从主仓库只读取的，哈希已记录在第 2 节。GC032 日志含 GBK 编码的进度字符，按字节计行。
8. **受跟踪文本文件的哈希差异。** WT 中 `.py` / `.md` 为 CRLF，主目录为 LF，SHA-256 不同；已核对换行转换后内容相同，第 2 节同时给出 blob id。数据 CSV 两处 SHA-256 相同。
9. **任务单期望输出格式的两处扩充。** `well_sources.csv` 在规定的 11 列之后追加了 4 列，`inputs/acquisition.csv` 在建议的 7 列之后追加了 5 列（时间标签、目录日期线索、类器官行数、证据、证据状态）；`input_manifest.csv` 在规定 6 列之外追加了 git_blob、location、main_repo_sha256_equal 三列。规定列的名称与顺序未改动。
10. **得分未在本任务中重算。** 第 4 节的 F 取自存量得分工作簿（状态 `stored_workbook_not_recomputed`）和 `论文数据整理.md` 抄录值；从 CSV 重新计算 F 的复现不在本任务范围内。
11. **未匹配、重复、排除项：均为 0。** 两天孔清单完全一致，没有只在一天出现的孔；孔号、原始 Name、规范孔号均无重复；没有孔被排除。
12. **复核后修正的三处表述（均不影响数字与结论）。** 独立复核指出本文件初稿有三处 minor 问题，经逐条核实均成立并已更正：(a) 初稿把 batch_id 与 plate_id、acquisition_date 一并写成「全部为 unknown」，对 FXN 不属实，已按异常项 1 改写，并为此重跑本地脚本（见第 3 节第 8 条），脚本不再写死 FXN 的 batch_id 字符串，而是取 CSV `Batch` 列实际取值；(b) 初稿把 `ATP_NEW` / `ATP_OLD` 的行号写作 L22–23，实际为 L25–26，已更正；(c) 初稿中 check_summary.json 的行数 1400 是按换行符计数，与其它文件所用的逐行拆分口径不一致，已统一为 1423 并在第 2 节写明口径。修正前后所有关键数字、分组计数和匹配数不变。

## 7. 验收标准核对

1. 「FXN 32 孔，GC032 36 孔，各队列孔号唯一，两天都有记录。FXN 各组 14/6/6/6，GC032 六组各 6。ATP 无缺失且一孔一值。」—— **通过**。依据：well_sources.csv 中 FXN 32 行、孔号唯一 32、两天均有记录 32；GC032 36 行、孔号唯一 36、两天均有记录 36；FXN 分组 Control (N/C) 14、20 μM 6、40 μM 6、80 μM 6；GC032 六组各 6；ATP 缺失 0 孔，重复取值 0 孔（原始 Name 与规范孔号均无重复）。
2. 「从同一份 well_sources.csv 汇总各组数和匹配数，报告未匹配、重复及排除项。」—— **通过**。依据：第 4 节的组级汇总与 check_summary.json 的 `group_counts` 均由脚本从同一份 well_sources.csv 计算；未匹配 0、未分组 0、重复 0、排除 0。
3. 「两份 GC ATP 表逐孔比较，单独记录来源核实状态。」—— **通过**（比较已完成；来源核实状态为「未取得原始记录」）。依据：`GC032_P5/ATP.xlsx` 与 `Data/FXN_2023_new（GC）/ATP.xlsx` 36 孔逐孔比较全部一致，逐孔结果在 LOCAL/results/T-01/per_well/gc_atp_compare.csv；来源核实状态单独记录在异常项 2（原始仪器导出未取得，状态 unknown）。
4. 「若原始文件或日期记录未取得，保留 unknown，不以 Result_Score 替代 F，也不把候选表自动复制到脚本路径。」—— **通过**。依据：未取得的记录均保留 unknown——plate_id 与 acquisition_date 两个队列为 unknown，batch_id 在 GC032 为 unknown（FXN 的 batch_id 来自原始 CSV 的 `Batch` 列实际取值，不是推定值，详见异常项 1）；`Data/FXN_2023_new（GC）/ATP.xlsx` 中的 `Result_Score` 列未被读取使用；三份候选 ATP 表只读比较，未复制、未作为来源。
