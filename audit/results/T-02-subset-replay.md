# T-02 结果 · subset-replay

## 1. 任务编号

| 项目 | 内容 |
|---|---|
| 任务编号 | T-02 |
| 名称 | subset-replay |
| 优先级 | P0 |
| 版本基准 | `4b123c7`（独立工作副本，detached worktree，位于本地结果目录 `wt_4b123c7/`，未改动任何受跟踪文件） |
| 执行日期 | 2026-12-17 |
| 问题 | 在原始运行环境中，能否重现 FXN 固定列的历史排序、GC032 的搜索结果和两套五主成分逐孔得分？ |

执行环境：Windows Server 2022（10.0.20348），Python 3.10.15（miniforge），numpy 1.26.4，pandas 2.3.3，scipy 1.10.1，scikit-learn 1.7.2，openpyxl 3.1.5。历史运行（2026-10-11）的依赖版本没有任何记录，记为 unknown。

**结论**：可以重现。FXN 固定列导出、GC032 搜索结果、FXN 自由搜索的历史排序与两套五主成分逐孔得分全部与历史记录一致，差异均在历史记录的四位小数舍入范围内。

## 2. 输入文件校验

路径相对基准提交 `4b123c7` 的工作副本。SHA-256 取自工作副本中实际读取的文件；文本文件在工作副本中为 CRLF（`core.autocrlf=true`），与主目录的 LF 文件哈希不同，故同时列出 git blob。

| 文件 | 相对路径 | SHA-256(前16位) | git blob | 行数/记录数 | 唯一性 | 缺失 |
|---|---|---|---|---|---|---|
| FXN D3 类器官表 | psd_pipeline/output_mednext2/organoids_0701.csv | da768af84504e27a | 9ff3364 | 11697 行 | 32 孔；Index 无重复 | 无 |
| FXN D5 类器官表 | psd_pipeline/output_mednext2/organoids_0703.csv | 4b63cd29ac155409 | f99ed30 | 10305 行 | 32 孔；与 D3 孔清单相同 | 无 |
| GC032 D3 类器官表 | psd_pipeline/output_gc032/organoids_0701.csv | db46bf753d2bc0b7 | 993b411 | 32567 行 | 36 孔 | 无 |
| GC032 D5 类器官表 | psd_pipeline/output_gc032/organoids_0703.csv | aba0aed0ff26fa13 | 1256dc8 | 25428 行 | 36 孔；与 D3 孔清单相同 | 无 |
| 冻结聚类模型 | model/Kmeans-scatt.pickle | 0d26db7e39872aba | cbe4862 | 含 kmeans、scaler、raw_to_final 三键 | — | 无 |
| GC032 ATP 表（未跟踪） | GC032_P5/ATP.xlsx | e2554f0ba7d1b5c4 | 未跟踪 | 36 条 | 规范孔号无重复、无缺失 | 无 |
| 导出脚本 | psd_pipeline/export_delta_scores.py | 09efc7c4e2e58960 | aad11b6b | 213 行；RAW11 在第 33–35 行 | — | 无 |
| 分组脚本 | psd_pipeline/plot_delta_vs_atp_figures.py | cb5ce19aa16efcc2 | 07d3e42c | 208 行 | — | 无 |
| 历史日志（固定列版） | psd_pipeline/output_mednext2/_export_k5_fixed_log.txt | f2255f0a0b81d1ae | 5b9f2ae | 26 行 | — | 依赖版本未记录 |
| 历史日志（自由搜索版） | psd_pipeline/output_mednext2/_export_k5_log.txt | d58f801c161c5eaf | c17126e | 26 行 | — | 依赖版本未记录 |
| FXN 20k 排行表（未跟踪） | psd_pipeline/output_mednext2/搜索组合排行_k5_FXN_20k.xlsx | 972a1de28f1d23b4 | 未跟踪 | “全部20000”页 20000 行 | 迭代号 1–20000 唯一 | GC032 没有对应的排行表 |
| 历史工作簿 FXN（未跟踪） | psd_pipeline/output_mednext2/MedNext_FXN2023_每孔得分_修正配方搜索最优.xlsx | e20dc78739cc06fb | 未跟踪 | 32 孔 | 孔号唯一 | 无 |
| 历史工作簿 GC032（未跟踪） | psd_pipeline/output_gc032/GC032_每孔得分_修正配方搜索最优.xlsx | d530c25a869ce82c | 未跟踪 | 36 孔 | 孔号唯一 | 无 |

补充说明：

- 类器官表的行数与孔数在四个文件上均与 T-01 的 `well_sources.csv` 一致；两天都有记录的孔 FXN 为 32/32，GC032 为 36/36，ATP 缺失 0。
- 候选特征从数据计算：48 个逐簇特征中 FXN 与 GC032 都有 42 个非常量列。两队列的常量列相同，均为 `Cavity_Volume_All_2`、`CavityNum_Avg_2`。
- 任务单指出排行表“未随基准提交提供”。本次使用的排行表是主仓库中 2026-10-11 的本地未跟踪文件，按原样复制到本地目录后读取，未作任何改动。

## 3. 执行命令

工作目录为基准提交的工作副本（下文记作 `WT`）；`LOCAL` 指本地独立结果目录 `E:/student/Private/student13/Measure_audit_local_20261217`。

1. 固定列导出重放（在 WT 中运行，输出重定向到日志；该命令会覆盖 WT 中两份每孔得分工作簿的副本，历史原件事先已备份到 `LOCAL/inputs_historical/`）：

   ```bash
   cd "$WT"
   MEDNEXT2_SEARCH_ITER=20000 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python psd_pipeline/export_delta_scores.py > "$LOCAL/logs/T-02/export_rerun.log" 2>&1
   ```

   耗时 40 秒，退出码 0。运行后把两份工作簿复制到 `LOCAL/results/T-02/regenerated/`。

2. 逐试次搜索重放（本地脚本，不导入有顶层导出的仓库脚本，而是用 ast 只取出 `export_delta_scores.py` 第 188 行之前的常量与函数定义，再逐行复刻 `run_dataset` 第 134–144 行的搜索循环）：

   ```bash
   cd "$LOCAL"
   PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python scripts/T-02/replay_search.py "$LOCAL/wt_4b123c7" "$LOCAL" > logs/T-02/replay_search.log 2>&1
   ```

3. 文件哈希：

   ```bash
   sha256sum "$LOCAL"/results/T-02/regenerated/*.xlsx
   git -C "$WT" ls-tree 4b123c7 -- psd_pipeline/output_mednext2/organoids_0701.csv   # 其余受跟踪文件同法
   git -C "$WT" status --porcelain      # 确认工作副本中没有受跟踪文件被修改
   ```

## 4. 关键数字

统计口径：Pearson r 与双侧 p 取 `scipy.stats.pearsonr`；Spearman 取 `scipy.stats.spearmanr` 的 ρ 与 p_spearman。r 的 95% CI 用 Fisher z 双侧变换；ρ 的 95% CI 用百分位 bootstrap（10000 次，`np.random.RandomState(42)`）。全部数字由同一份 `scores_k5.csv` 按队列重算，保留 F 的原始符号。RGS 为 F 乘以队列内 sign(Pearson(F, ATP)) 后再除以对照孔均值，因此 RGS 的 r、ρ 与 F 的绝对值相同、符号恒为正。

| run_id | 队列 | 得分类型 | n | r | p | ρ | p_spearman | r 的 95% CI | ρ 的 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| T02_FXN_fixed16 | FXN | F | 32 | +0.9300 | 1.42e-14 | +0.9075 | 7.88e-13 | [+0.8602, +0.9656] | [+0.8581, +0.9495] |
| T02_FXN_fixed16 | FXN | RGS | 32 | +0.9300 | 1.42e-14 | +0.9075 | 7.88e-13 | [+0.8602, +0.9656] | [+0.8581, +0.9495] |
| T02_FXN_search_replay | FXN | F | 32 | −0.9338 | 6.21e-15 | −0.9211 | 8.00e-14 | [−0.9675, −0.8677] | [−0.9585, −0.8737] |
| T02_FXN_search_replay | FXN | RGS | 32 | +0.9338 | 6.21e-15 | +0.9211 | 8.00e-14 | [+0.8677, +0.9675] | [+0.8737, +0.9585] |
| T02_GC032_search_replay | GC032 | F | 36 | +0.8303 | 3.77e-10 | +0.8759 | 2.65e-12 | [+0.6900, +0.9105] | [+0.7905, +0.9359] |
| T02_GC032_search_replay | GC032 | RGS | 36 | +0.8303 | 3.77e-10 | +0.8759 | 2.65e-12 | [+0.6900, +0.9105] | [+0.7905, +0.9359] |
| T02_FXN_all42 | FXN | F（全 42 特征基线） | 32 | −0.7379 | 1.44e-06 | −0.7563 | 5.54e-07 | [−0.8643, −0.5241] | [−0.8652, −0.6118] |
| T02_GC032_all42 | GC032 | F（全 42 特征基线） | 36 | +0.7373 | 2.92e-07 | +0.8229 | 7.32e-10 | [+0.5394, +0.8580] | [+0.7170, +0.9021] |

与历史记录的比较（未舍入值见 `score_metrics.csv` 与 `comparison_summary.json`）：

| 比较项 | 本次重放 | 历史记录 | 差异 |
|---|---|---|---|
| FXN 固定 16 特征 r / p / ρ | +0.929956 / 1.4223e-14 / +0.907525 | +0.9300 / 1.42e-14 / +0.9075 | 均在四位小数舍入内 |
| GC032 搜索最优 r / p / ρ | +0.830285 / 3.7720e-10 / +0.875933 | +0.8303 / 3.77e-10 / +0.8759 | 均在四位小数舍入内 |
| FXN 自由搜索最优 r / p / ρ | −0.933833 / 6.2145e-15 / −0.921089 | −0.9338 / 6.21e-15 / −0.9211 | 均在四位小数舍入内 |
| FXN 全 42 特征 r / ρ | −0.737950 / −0.756301 | −0.7379 / −0.7563 | 一致 |
| GC032 全 42 特征 r / ρ | +0.737254 / +0.822909 | +0.7373 / +0.8229 | 一致 |
| 选中特征列表 | FXN 16 列、19 列；GC032 16 列 | 同 | 逐列相同，顺序相同 |
| 固定列导出日志正文 | 见 `export_rerun.log` | `_export_k5_fixed_log.txt` | 去掉 `[Done]` 与换行符后逐字符相同 |

搜索过程的数字：

| 项目 | FXN 自由搜索重放 | GC032 搜索重放 |
|---|---|---|
| 实际尝试次数 | 20000 | 20000 |
| 随机种子 | 42 | 42 |
| 最优试次（从 0 计） | 6911 | 19974 |
| 最优 \|r\| | 0.933833 | 0.830285 |
| 最优组合的特征数 | 19 | 16 |
| 候选特征数范围 | 14–42 | 14–42 |
| 不重复的组合数 | 18470 | 18470 |
| 重复出现的试次数 | 1530 | 1530 |
| 与最优值并列的试次数 | 1 | 1 |
| 与历史排行表逐试次比对 | 20000 行组合、特征数、四位小数 \|r\| 全部一致 | 无历史排行表，replay_only |

FXN 排行表中的“迭代”号从 1 计，对应本次试次号加 1：排行表第 1–3 名的迭代号为 6912、585、19879，对应试次 6911、584、19878。排行表按四位小数排序，并列时名次与本次按未舍入值排出的名次不完全相同：20000 行中名次完全一致的有 4035 行，名次的 Spearman 相关为 0.99996。最优试次不受并列影响。

工作簿逐孔比较：两份重生成的四位小数工作簿与历史工作簿在全部孔、全部列（ATP、F得分、16 个特征列）上的最大绝对差均为 0；重生成工作簿的 F得分 与全精度 F 取四位小数后逐孔一致（FXN 32/32，GC032 36/36）。

## 5. 生成文件路径

已提交到分支：

- `audit/results/T-02-subset-replay.md`（本文件）

仅本地保存（路径相对 `LOCAL`，行数按逐行拆分计数）：

| 路径 | 行数 | 内容 |
|---|---|---|
| results/T-02/search_trials.csv | 40000 | 逐试次搜索记录：run_id、cohort、seed、trial、feature_names、n_features、pearson_abs、rank、selected |
| results/T-02/scores_k5.csv | 168 | 未舍入逐孔得分：run_id、cohort、well_id、group、F、sign、RGS、ATP（5 个 run_id） |
| results/T-02/score_metrics.csv | 10 | 每个run_id × 得分类型的 n、r、p、ρ、p_spearman 及两个 CI |
| results/T-02/fit_manifest.json | 1797 | 每个run_id 的 commit、versions、input_hashes、model_hash、feature_order、fit_wells、means、scales、pca_mean、components、weights、rank_policy 等 |
| results/T-02/comparison_summary.json | 317 | 与历史日志、排行表、工作簿的比较结果及输入校验 |
| results/T-02/regenerated/MedNext_FXN2023_每孔得分_修正配方搜索最优.xlsx | — | 重生成的 FXN 工作簿（SHA-256 62583ac34eea10dc） |
| results/T-02/regenerated/GC032_每孔得分_修正配方搜索最优.xlsx | — | 重生成的 GC032 工作簿（SHA-256 0759c2664224d740） |
| scripts/T-02/replay_search.py | 344 | 逐试次搜索重放脚本 |
| logs/T-02/export_rerun.log | 25 | 固定列导出重放的控制台输出 |
| logs/T-02/replay_search.log | 340 | 搜索重放的控制台输出 |

工作簿与 PNG 属于逐孔结果和图像，按任务单“交付边界”只在本地保存。

## 6. 异常项

1. **历史运行的依赖版本 unknown。** 两份历史日志都没有记录 Python、scikit-learn 等版本。本次在当前环境（scikit-learn 1.7.2）下重放，结果与历史一致，但不能据此证明历史运行使用的版本与当前相同。
2. **GC032 没有历史排行表。** GC032 的 20000 次搜索只能与历史日志中的最优值比较，逐试次排序无原始记录可比，标记为 replay_only。
3. **排行表不是基准提交的一部分。** `搜索组合排行_k5_FXN_20k.xlsx` 是未跟踪的本地文件，其生成时间和生成脚本在仓库中没有记录，只能确认其内容与本次重放逐行一致。
4. **排行表的名次存在并列。** 排行表按四位小数排序，与按未舍入值计算的名次只有 4035/20000 行完全一致；最优的 3 个试次一致，不影响结论。
5. **常量列。** 两个队列都有 2 个常量特征（`Cavity_Volume_All_2`、`CavityNum_Avg_2`），按源码逻辑（`nunique() > 1`）不进入搜索。GC032 的最终特征数 16 是从数据算出的，不是预设。
6. **重生成工作簿的文件哈希与历史工作簿不同**（FXN：e20dc787… 对 62583ac3…；GC032：d530c25a… 对 0759c266…），但单元格数值逐孔逐列完全一致；差异来自 xlsx 文件内部的元数据（如时间戳）。
7. **工作副本中的工作簿副本被覆盖。** 运行 `export_delta_scores.py` 时按预期覆盖了工作副本中两份工作簿的副本。历史原件保存在 `LOCAL/inputs_historical/`，主仓库中的文件未被触碰。
8. **CSV 文件哈希不受换行符影响，脚本哈希受影响。** 两份导出与分组脚本在工作副本中为 CRLF，与主目录的 LF 文件 SHA-256 不同，内容一致，表中同时给出 git blob。
9. **中断的中间产物未采信。** 执行过程中有一组由已中断的子任务留下的中间文件，因其对应脚本无法运行，已整体移入 `results/T-02/_partial_agent_20261217_1353/` 留档，本文件的数字全部来自上述可重跑的脚本输出。

## 7. 验收标准核对

1. 「每次自动搜索按实际尝试保留 20000 行，seed 42。」—— **通过**。`search_trials.csv` 中 FXN 与 GC032 各 20000 行，seed 均为 42。FXN 固定列导出没有新试次，使用独立的 run_id（T02_FXN_fixed16），在 `search_trials.csv` 中没有行。候选维数由数据计算（两队列均为 42 个非常量列，已记录 2 个常量列），GC032 的最终 16 列是搜索得到的。
2. 「每个定版运行 FXN 32 孔、GC032 36 孔，各队列唯一且对照均值非零。」—— **通过**。5 个 run_id 的孔数分别为 32 或 36，孔号均唯一。对照孔的有符号 F 均值：FXN 固定 16 列为 0.928124，FXN 搜索重放为 1.220834，GC032 搜索重放为 1.512824，均非零。
3. 「每个得分版本均从同一份 scores_k5.csv 分队列重算 Pearson 双侧 r/p 与 Spearman，保留原始符号，记录与日志和四位小数表的逐孔比较。」—— **通过**。第 4 节全部数字出自同一份 `scores_k5.csv`。F 保留原始符号（FXN 搜索重放为负）。与日志的比较和与四位小数工作簿的逐孔比较均已记录，差异在舍入范围内。
4. 「无原始排行时标记 replay_only。」—— **通过**。GC032 没有原始排行表，已在 `comparison_summary.json` 与异常项 2 中标记 replay_only。
