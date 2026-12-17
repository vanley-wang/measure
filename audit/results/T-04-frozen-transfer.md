# T-04 结果 · frozen-transfer

## 1. 任务编号

| 项目 | 内容 |
|---|---|
| 任务编号 | T-04 |
| 名称 | frozen-transfer |
| 优先级 | P1 |
| 版本基准 | `4b123c7`（独立工作副本，detached worktree，位于本地结果目录 `wt_4b123c7/`，未改动任何受跟踪文件） |
| 执行日期 | 2026-12-17 |
| 问题 | 仅使用 FXN 确定五主成分评分规则后，原样应用到 GC032 的逐孔输出和统计量是多少？ |

执行环境：Windows Server 2022（10.0.20348），Python 3.10.15（miniforge），numpy 1.26.4，pandas 2.3.3，scipy 1.10.1，scikit-learn 1.7.2。

**结论**：冻结迁移不成立。把 FXN 上确定的 16 列、标准化参数、5 个主成分载荷和权重原样应用到 GC032 后，有符号得分 F 与 ATP 的 Pearson r = +0.059（p = 0.73，95% CI [−0.275, +0.380]），Spearman ρ = +0.455（p = 0.0053）。FXN 自身同一套规则为 r = +0.9300。GC032 上论文口径的 r = +0.8303 来自 GC032 本地的 20k 子集搜索（见 T-02），不是 FXN 规则的迁移结果。

## 2. 输入文件校验

路径相对基准提交 `4b123c7` 的工作副本。SHA-256 取自工作副本中实际读取的文件；文本文件在工作副本中为 CRLF，故同时列出 git blob。

| 文件 | 相对路径 | SHA-256(前16位) | git blob | 行数/记录数 | 唯一性 | 缺失 |
|---|---|---|---|---|---|---|
| GC032 D3 类器官表 | psd_pipeline/output_gc032/organoids_0701.csv | db46bf753d2bc0b7 | 993b411 | 32567 行 | 36 孔；孔号无重复 | 无 |
| GC032 D5 类器官表 | psd_pipeline/output_gc032/organoids_0703.csv | aba0aed0ff26fa13 | 1256dc8 | 25428 行 | 36 孔；与 D3 孔清单相同 | 无 |
| FXN D3 / D5 类器官表（自检用） | psd_pipeline/output_mednext2/organoids_0701.csv、organoids_0703.csv | da768af84504e27a、4b63cd29ac155409 | 9ff3364、f99ed30 | 11697 / 10305 行 | 32 孔 | 无 |
| 冻结聚类模型 | model/Kmeans-scatt.pickle | 0d26db7e39872aba | cbe4862 | 含 kmeans、scaler、raw_to_final 三键 | — | 模型拟合样本清单缺失（unknown） |
| GC032 ATP 表（未跟踪） | GC032_P5/ATP.xlsx | e2554f0ba7d1b5c4 | 未跟踪 | 36 条 | 规范孔号无重复、无缺失 | 无 |
| FXN 拟合参数（T-02 产物） | 本地 results/T-02/fit_manifest.json 的 `T02_FXN_fixed16` | 18a1dcb6fde1c907 | 不适用 | 16 列、5 主成分；components 为 5×16 | — | 无 |
| 导出脚本（只读取定义） | psd_pipeline/export_delta_scores.py | 09efc7c4e2e58960 | aad11b6b | 213 行 | — | 无 |
| 分组脚本（只读取 FXN_WELLS / GC_WELLS） | psd_pipeline/plot_delta_vs_atp_figures.py | cb5ce19aa16efcc2 | 07d3e42c | 208 行 | — | 无 |
| 四主成分参考脚本 | psd_pipeline/gc032_transfer_eval.py | 99beec1ba2c86c79 | 2fa8184 | 第 24 行 `N_PC = 4` | — | 未用于计算，仅作流程参考 |
| 开发/评价样本归属表 | inputs/splits.csv（建议路径） | — | — | 0 行 | — | **缺失**，donor_id、batch_id 记为 unknown |

补充说明：

- GC032 类器官表合计 57995 行，时点由 `Index` 是否含 `_0701_` 判定，D3 为 32567 行、D5 为 25428 行；与表中 `Day` 列的判定不一致的行数为 0。
- 逐孔 Delta 表 36 行，孔号唯一；36 孔都有 D3 与 D5 两天记录；36 孔全部分到六个组，每组 6 孔，无未分组孔。
- 16 个固定列在 GC032 上全部存在，缺失值 0 个，非常量（`Cavity_Volume_All_4` 只有 2 个取值，`CavityNum_Avg_4` 只有 3 个取值）。缺失值处理规则与导出脚本一致：如有缺失填 0，本次未触发。
- ATP 在打分完成后才连接。连接前的逐孔 F 已先单独落盘（`stage_scores_before_ATP.csv`），其哈希与连接后的 F 一致。

## 3. 执行命令

工作目录为本地结果目录 `E:/student/Private/student13/Measure_audit_local_20261217`（下文记作 `LOCAL`）；`WT` 为 `LOCAL/wt_4b123c7`。

```bash
cd "$LOCAL"
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python scripts/T-04/evaluate_frozen_k5.py "$LOCAL/wt_4b123c7" "$LOCAL" > logs/T-04/evaluate_frozen_k5.log 2>&1
PYTHONUTF8=1 PYTHONIOENCODING=utf-8 python scripts/verify-T-04/recompute.py "$LOCAL/wt_4b123c7" "$LOCAL" > logs/T-04/verify_recompute.log 2>&1
```

`evaluate_frozen_k5.py` 的做法：

1. 用 `ast` 读取 `export_delta_scores.py` 中数据集顶层导出之前的全部定义，并读取 `plot_delta_vs_atp_figures.py` 里的 `GC_WELLS`，不执行两个脚本的顶层代码。
2. 用 `model/Kmeans-scatt.pickle` 给 GC032 类器官打标签，用导出脚本的 `delta_table` 生成逐孔 Delta 表，此时传入空的 ATP 对照，表内 ATP 全为空值。
3. 只做变换：`z = (X − means) / scales`，减去 FXN 的 PCA 均值，投影到 FXN 的 5×16 载荷，再按 FXN 的归一化权重加权得到 F。GC032 上没有重新选列、重新标准化、重新选主成分数或重新确定方向。
4. 落盘 F 后再连接 ATP。RGS = F × sign_train ÷ NC 组 6 孔的平均值，sign_train 和对照孔都来自 FXN 的拟合记录和预先指定的分组。

## 4. 关键数字

评价队列 GC032，n = 36。Pearson r 的双侧 p 来自 `scipy.stats.pearsonr`，r 的 95% CI 用 Fisher z 变换；ρ 的 95% CI 用百分位自助法（10000 次，`np.random.RandomState(42)`）。

| 得分 | FXN 开发集（T-02 复现） | GC032 冻结迁移（本任务） | p | r 95% CI | ρ | p_spearman | ρ 95% CI |
|---|---|---|---|---|---|---|---|
| F | r = +0.9300（n = 32） | **r = +0.0588** | 0.7335 | [−0.2751, +0.3800] | **+0.4546** | 0.0053 | [+0.1297, +0.7448] |
| RGS | — | r = +0.0588 | 0.7335 | [−0.2751, +0.3800] | +0.4546 | 0.0053 | [+0.1297, +0.7448] |

对照：同一份 GC032 数据经本地 20k 子集搜索得到的得分，r = +0.8303（p = 3.77e-10，ρ = +0.8759，T-02 的 `T02_GC032_search_replay`）。

| 项目 | 数值 |
|---|---|
| run_id | `T04_GC032_frozen_FXN_k5` |
| 拟合队列 / 评价队列 | FXN / GC032 |
| 列数 / 主成分数 | 16 / 5 |
| sign_train | +1（因此 RGS 与 F 的相关统计量相同） |
| 对照来源 | GC032 的 NC 组，6 孔，按 `GC_WELLS` 预先指定；对照孔带符号 F 的均值 = 1.2263 |
| split_status | retrospective_transfer |
| 模型 SHA-256 | 0d26db7e39872aba8acab64a5c637b27a25a107afc03b9ee17757ab596c8f2f9 |
| 实现自检 | 同一套变换回代 FXN，与 T-02 的 F 最大绝对差 4.4e-16 |
| 独立复算 | 另写透视表重建 Delta 表，用 sklearn 的 `StandardScaler.transform` 与 `PCA.transform` 重做变换，F 最大绝对差 9.4e-16；r、p、ρ 与上表一致；换种子（7）和 1000 次重采样得到 ρ 的 95% CI [ +0.1444, +0.7488]，与上表吻合 |

分组汇总（每组 6 孔，用于解释相关系数为何偏低）：

| 组 | n | RGS 均值 ± SEM | ATP 相对值（NC = 100%） |
|---|---|---|---|
| NC | 6 | 1.000 ± 1.265 | 100.00 |
| 5-FU | 6 | 1.111 ± 0.402 | 12.22 |
| 5FU+Ox | 6 | −3.275 ± 3.915 | 21.47 |
| Gem+5FU | 6 | 0.562 ± 0.102 | 0.14 |
| Gem+Cis | 6 | −0.565 ± 0.308 | 0.10 |
| Gem+Ox | 6 | −0.435 ± 0.482 | 0.09 |

## 5. 生成文件路径

逐孔结果和运行记录只保存在本地结果目录，未提交到仓库。仓库内只新增本文件。

| 文件（相对 `LOCAL/`） | 内容 |
|---|---|
| results/T-04/frozen_gc032_scores.csv | 36 行，列为 `run_id,well_id,group,F,sign_train,RGS,ATP,model_sha256` |
| results/T-04/frozen_gc032_metrics.csv | 2 行（F、RGS），列为 `run_id,score_type,n,r,p,rho,p_spearman,r_ci_lo,r_ci_hi,rho_ci_lo,rho_ci_hi,fit_cohort,eval_cohort,split_status` |
| results/T-04/transfer_steps.csv | 7 行，列为 `run_id,stage,fit_cohort,feature_order_hash,atp_access,predictions_hash` |
| results/T-04/stage_scores_before_ATP.csv | 连接 ATP 之前的逐孔 F，36 行 |
| results/T-04/group_summary.csv | 分组汇总，6 行 |
| results/T-04/summary.json | 输入哈希、版本、特征状态、聚类组成等 |
| scripts/T-04/evaluate_frozen_k5.py | 迁移评价脚本 |
| scripts/verify-T-04/recompute.py | 独立复算脚本 |
| logs/T-04/evaluate_frozen_k5.log、verify_recompute.log | 运行日志 |
| audit/results/T-04-frozen-transfer.md | 本文件 |

`transfer_steps.csv` 的七个阶段依次为：GC032 打标签、生成 Delta 表、FXN 标准化、FXN 主成分变换、FXN 权重打分、按 NC 归一、连接 ATP 评价。前六个阶段的 `atp_access` 均为 no，只有最后一个阶段为 yes。

## 6. 异常项

1. **冻结迁移的线性相关接近零。** r = +0.0588，置信区间跨过 0。秩相关 ρ = +0.4546 达到显著，但远低于 GC032 本地搜索的 +0.8759。论文中 GC032 的 r = +0.8303 不能表述为“FXN 规则在外部队列上的验证”。
2. **不是单孔离群造成的。** F 的取值范围是 −27.9 到 +4.2，3 孔的 |RGS| 大于 3；去掉最极端的一孔后 r 也只有 +0.157。
3. **冻结聚类模型在 GC032 上几乎只给出一个类。** GC032 有 98.13% 的类器官被分到同一类（FXN 为 69.09%），其余三类合计不到 2%。16 个固定列是按簇汇总的 Delta 特征，其中簇 4 的 `Cavity_Volume_All_4` 在 GC032 上只有 2 个取值，`CavityNum_Avg_4` 只有 3 个取值。这是与迁移失效同时出现的现象，本任务没有做因果验证。
4. **样本归属表缺失。** `inputs/splits.csv` 不存在，两队列的 donor_id、batch_id 均为 unknown，无法排除样本或批次交集。两队列有 20 个孔号字符串相同，但它们是不同队列、不同采集批次，孔号相同不代表同一样本；两队列都用 0701/0703 作时点编码，GC032 的实际采集目录日期为 20241101/20241105（见 T-01）。
5. **GC032 属于回顾性使用。** GC032 数据此前已用于本地子集搜索和论文配图，所以 split_status 记为 retrospective_transfer。FXN 这套规则本身的拟合没有接触 GC032 数据。
6. **聚类模型的拟合样本清单缺失。** 模型来自 ICC 数据（项目记忆记录为 K6 加 numeric_map），但没有可核对的样本清单，记为 unknown。
7. **核对脚本的更正。** 独立复算脚本前两次运行没有通过：第一次在归一化一步报错退出，第二次得到的 r 为 +0.663，与主脚本不一致。两次的原因都在复算脚本：一次是透视表索引多出簇的一层，一次是所有簇的列都取了簇 1 的行，导致簇 2–4 的特征全为 0。修正后两份结果一致，最终以一致的数值为准。
8. `psd_pipeline/gc032_transfer_eval.py` 为四主成分配置，与本任务的五主成分口径不同，没有使用。

## 7. 验收标准核对

| 要求 | 状态 | 依据 |
|---|---|---|
| FXN 开发清单 32 孔 | 满足 | FXN 拟合记录为 32 孔（T-02），回代自检一致 |
| GC032 36 个唯一目标孔 | 满足 | Delta 表 36 行，孔号唯一，ATP 36/36 |
| 固定 16 列与 5 个主成分 | 满足 | `components` 为 5×16，列顺序取自 FXN 拟合记录 |
| 记录缺失或常量特征的处理 | 满足 | 缺失 0、常量 0，处理规则已写明 |
| GC032 不参与拟合、筛选与方向选择 | 满足 | 七个阶段中前六个不接触 ATP，无重新拟合 |
| 原始有符号 F 为主输出，RGS 单列说明对照来源 | 满足 | F 与 RGS 分列，对照为 NC 组 6 孔 |
| 从同一份得分表分别重算 F 和 RGS 的相关 | 满足 | 两个得分的统计量都从 `frozen_gc032_scores.csv` 计算 |
| 记录样本和批次交集、既往数据用途，未知项标 unknown | 部分 | 既往用途已记录；样本与批次交集因归属表缺失记为 unknown |
| 只产出结果文件，不改论文正文，逐孔结果不上传 | 满足 | 仓库内只新增本文件 |
