# ============================================================
# MedNext v2 — Step B/C/D
#   B: 极端值剔除  log1p(Volume) > mean+3SD (D3+D5 合并池)
#      → excluded_organoids.xlsx(含贴边界/球形度佐证 + 孔分布)
#   C: 联合聚类    log1p → StandardScaler(fit on clean) → KMeans K6
#      → 簇中心与论文 ICC 四表型参考中心(log后, MedNext标准化空间)
#        最近邻匹配命名合并 K4 (杜绝 NUMERIC_MAP 硬编码错位)
#   D: 全部类器官(含极端值) predict 打标签 → 逐孔逐表型48特征聚合
#      → Delta = D5−D3 (32孔) → PCA 加权F → ATP(新表) 验证
#      主分析(剔除极端值) + 敏感性(含极端值) 双口径
# 输出: psd_pipeline/output_mednext2/
# ============================================================
import os, sys, time, random, warnings
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.environ.get('MEDNEXT2_OUT_DIR', os.path.join(HERE, 'output_mednext2'))
ICC_DIR = os.path.join(os.path.dirname(HERE), 'Data', 'FXN_2023_new（ICC）')
os.makedirs(OUT_DIR, exist_ok=True)

BATCHES = ['FXN_0701', 'FXN_0703']
FEATURES = ['Organoids_Volume', 'Organoids_Volume_Fill', 'Organoids_Surface',
            'Cavity_Volume', 'CavityNum', 'LongAxis', 'ShortAxis',
            'Wall_Thickness', 'Sphericity', 'Scatt_Mean', 'Scatt_STD']
LOG_COLS = ['Organoids_Volume', 'Organoids_Volume_Fill', 'Organoids_Surface',
            'Cavity_Volume', 'CavityNum', 'LongAxis', 'ShortAxis',
            'Scatt_Mean', 'Scatt_STD']          # 重尾 → log1p
# Wall_Thickness / Sphericity 为比值型, 不取 log

AGGREGATES = {
    'Cavity_Volume_All':  ('sum',  'Cavity_Volume'),
    'Volume_Fill_Avg':    ('mean', 'Organoids_Volume_Fill'),
    'Volume_Avg':         ('mean', 'Organoids_Volume'),
    'Surface_Avg':        ('mean', 'Organoids_Surface'),
    'Long_Axis_Avg':      ('mean', 'LongAxis'),
    'Short_Axis_Avg':     ('mean', 'ShortAxis'),
    'Cyst_Thick_Avg':     ('mean', 'Wall_Thickness'),
    'Sphericity_Avg':     ('mean', 'Sphericity'),
    'Scatt_Mean_Avg':     ('mean', 'Scatt_Mean'),
    'Scatt_STD_Avg':      ('mean', 'Scatt_STD'),
    'CavityNum_Avg':      ('mean', 'CavityNum'),
}
N_MERGED = 4
N_PC = 4
RANDOM_SEED = 42
N_SEARCH = int(os.environ.get('MEDNEXT2_SEARCH_ITER', '20000'))

ATP_DB = {
    'B10': 601300, 'B11': 11180000, 'B2': 5391000, 'B3': 6538000,
    'B4': 7103000, 'B5': 511900, 'B6': 404500, 'B7': 403900,
    'B8': 312700, 'B9': 140300, 'C10': 211800, 'C11': 13930000,
    'C2': 6336000, 'C3': 8336000, 'C4': 6800000, 'C5': 330900,
    'C6': 238900, 'C7': 682100, 'C8': 211300, 'C9': 465900,
    'D11': 11240000, 'E11': 14700000, 'F10': 21910000, 'F11': 11180000,
    'F2': 18240000, 'F3': 14110000, 'F4': 13740000, 'F5': 17250000,
    'F6': 20320000, 'F7': 20000000, 'F8': 17170000, 'F9': 15830000,
}

# ================================================================
# 载入 Step A 输出
# ================================================================
print('=' * 64)
print('  Load Step A measurements')
print('=' * 64)
dfs = {}
for batch in BATCHES:
    p = os.path.join(OUT_DIR, f'organoids_{batch[4:]}.csv')
    df = pd.read_csv(p)
    df['Day'] = 'D3' if batch.endswith('0701') else 'D5'
    dfs[batch] = df
    print(f'  {batch}: {len(df)} organoids, {df["Well"].nunique()} wells')
all_org = pd.concat(dfs.values(), ignore_index=True)
print(f'  Total: {len(all_org)}')

# ================================================================
# STEP B: 极端值剔除
# ================================================================
print(f'\n{"="*64}\n  STEP B: Outlier removal (log1p(Vol) > mean+3SD, pooled D3+D5)\n{"="*64}')

lv = np.log1p(all_org['Organoids_Volume'].values.astype(float))
mu, sd = lv.mean(), lv.std()
thr = mu + 3 * sd
is_out = lv > thr
all_org['LogVol'] = lv
all_org['IsOutlier'] = is_out

print(f'  log1p(Vol): mean={mu:.3f}, sd={sd:.3f}, threshold={thr:.3f}')
print(f'  Outliers: {is_out.sum()} / {len(all_org)} ({is_out.sum()/len(all_org)*100:.2f}%)')

excl = all_org.loc[is_out, ['Index', 'Well', 'Day', 'Organoids_Volume',
                            'Organoids_Volume_Fill', 'LogVol', 'BorderTouch',
                            'Sphericity', 'Cavity_Volume']].copy()
excl['BorderTouch'] = excl['BorderTouch'].astype(bool)
excl.to_excel(os.path.join(OUT_DIR, 'excluded_organoids.xlsx'), index=False)
print(f'  Saved excluded_organoids.xlsx')

per_well = excl.groupby('Well').size().sort_values(ascending=False)
print(f'  Outlier per-well concentration (top 8):')
for w, n in per_well.head(8).items():
    tot = (all_org['Well'] == w).sum()
    print(f'    {w}: {n} / {tot} ({n/tot*100:.1f}%)')
print(f'  BorderTouch among outliers: {excl["BorderTouch"].mean()*100:.1f}% '
      f'(vs {all_org["BorderTouch"].mean()*100:.1f}% overall)')

# ================================================================
# STEP C: 联合聚类 + 论文参考中心匹配
# ================================================================
print(f'\n{"="*64}\n  STEP C: Joint KMeans K6 (clean) + paper reference-center matching\n{"="*64}')

clean = all_org.loc[~is_out].copy()

def log_features(df):
    X = df[FEATURES].astype(float).copy()
    for c in LOG_COLS:
        X[c] = np.log1p(X[c])
    return X.values

X_clean = log_features(clean)
scaler_k6 = StandardScaler().fit(X_clean)
X_std = scaler_k6.transform(X_clean)
kmeans = KMeans(n_clusters=6, random_state=RANDOM_SEED, n_init=10)
k6_clean = kmeans.fit_predict(X_std)
print(f'  K6 sizes (clean, n={len(clean)}):')
for i in range(6):
    n = (k6_clean == i).sum()
    print(f'    C{i}: {n:>7,} ({n/len(k6_clean)*100:>5.1f}%)')

# --- 论文 ICC 参考中心(log1p 后, 用 MedNext 的 scaler 标准化) ---
icc_frames = []
for bdir in ['FXN_20230701', 'FXN_20230703']:
    for f in sorted(os.listdir(os.path.join(ICC_DIR, bdir, 'cluster_merge'))):
        if f.endswith('.xlsx'):
            icc_frames.append(pd.read_excel(os.path.join(ICC_DIR, bdir, 'cluster_merge', f)))
icc = pd.concat(icc_frames, ignore_index=True)
pheno_names = {}
for c in range(N_MERGED):
    sub = icc.loc[icc['Cluster'] == c]
    pheno_names[c] = sub['Phenotype_Desc'].mode().iloc[0] if len(sub) else f'P{c}'
print(f'  ICC phenotype names: ' + ', '.join(f'{c}:{pheno_names[c]}' for c in range(4)))

X_icc = icc[FEATURES].astype(float).copy()
for c in LOG_COLS:
    X_icc[c] = np.log1p(X_icc[c])
ref_centers_raw = np.vstack([X_icc.loc[icc['Cluster'] == c].mean().values for c in range(4)])
ref_centers_std = scaler_k6.transform(ref_centers_raw)

# --- K6 中心 → 最近论文表型 ---
centers_std = kmeans.cluster_centers_
dist = np.linalg.norm(centers_std[:, None, :] - ref_centers_std[None, :, :], axis=2)
k6_to_pheno = dist.argmin(axis=1)
print(f'\n  K6 -> phenotype mapping (MedNext standardized log space):')
mapping_rows = []
for i in range(6):
    for c in range(4):
        mapping_rows.append({'K6_Center': i, 'Phenotype_C': c,
                             'Phenotype_Name': pheno_names[c],
                             'Distance': dist[i, c],
                             'Assigned': int(k6_to_pheno[i] == c),
                             'K6_Size_Clean': int((k6_clean == i).sum())})
    print(f'    C{i} (n={ (k6_clean==i).sum():>6,}) -> C{k6_to_pheno[i]} '
          f'({pheno_names[k6_to_pheno[i]]}), d={dist[i, k6_to_pheno[i]]:.2f}')
pd.DataFrame(mapping_rows).to_excel(os.path.join(OUT_DIR, 'k6_to_phenotype_mapping.xlsx'), index=False)

def to_k4(k6_labels):
    return np.array([k6_to_pheno[l] for l in k6_labels])

# 全部类器官(含极端值)打标签: predict 不改中心
k6_all = kmeans.predict(scaler_k6.transform(log_features(all_org)))
all_org['Cluster'] = to_k4(k6_all)
clean['Cluster'] = to_k4(k6_clean)

print(f'\n  K4 merged (all organoids incl. outliers):')
for c in range(4):
    n = (all_org['Cluster'] == c).sum()
    print(f'    C{c} ({pheno_names[c]}): {n:>7,} ({n/len(all_org)*100:>5.1f}%)')

import pickle
pickle.dump({'kmeans': kmeans, 'scaler': scaler_k6, 'k6_to_pheno': k6_to_pheno,
             'pheno_names': pheno_names, 'log_cols': LOG_COLS,
             'outlier_rule': {'mean': mu, 'sd': sd, 'thr': thr}},
            open(os.path.join(OUT_DIR, 'mednext2_cluster_model.pkl'), 'wb'))

# ================================================================
# STEP D: 逐孔聚合 → Delta → PCA → ATP
# ================================================================
def aggregate_wells(df_org, include_outliers):
    """返回 {well: {feature: value}}, 每孔每天一行48特征。"""
    use = df_org if include_outliers else df_org[~df_org['IsOutlier']]
    out = {}
    for (well, day), g in use.groupby(['Well', 'Day']):
        rec = {}
        for c in range(N_MERGED):
            sub = g[g['Cluster'] == c]
            n = len(sub)
            rec[f'Number_{c+1}'] = n
            for out_col, (agg, src) in AGGREGATES.items():
                if n == 0:
                    rec[f'{out_col}_{c+1}'] = 0.0
                elif agg == 'sum':
                    rec[f'{out_col}_{c+1}'] = float(sub[src].sum())
                else:
                    rec[f'{out_col}_{c+1}'] = float(sub[src].mean())
        out[(well, day)] = rec
    return out

def build_delta(df_org, include_outliers):
    agg = aggregate_wells(df_org, include_outliers)
    wells = sorted(set(w for w, d in agg))
    rows = []
    for w in wells:
        if (w, 'D3') not in agg or (w, 'D5') not in agg:
            continue
        d5, d3 = agg[(w, 'D5')], agg[(w, 'D3')]
        keys = sorted(d3.keys())
        rows.append({'Well_ID': w, **{k: d5[k] - d3[k] for k in keys}})
    df = pd.DataFrame(rows)
    df['ATP'] = df['Well_ID'].map(ATP_DB)
    return df

def pca_r(df_delta, feat_cols):
    d = df_delta.dropna(subset=['ATP'])
    X = d[feat_cols].fillna(0).values
    y = d['ATP'].values
    ss = StandardScaler()
    Xs = ss.fit_transform(X)
    pc = PCA(n_components=min(N_PC, len(feat_cols)), random_state=RANDOM_SEED)
    P = pc.fit_transform(Xs)
    w = pc.explained_variance_ratio_; w = w / w.sum()
    F = P @ w
    r, p = pearsonr(F, y)
    rho, _ = spearmanr(F, y)
    return r, p, rho, F, y, d['Well_ID'].values

def search_best(df_delta, feat_cols, n_iter):
    d = df_delta.dropna(subset=['ATP'])
    X_full = d[feat_cols].fillna(0).values
    y = d['ATP'].values
    nf = len(feat_cols)
    rng = np.random.RandomState(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    best = (-1, None)
    t0 = time.time()
    for it in range(n_iter):
        n_sel = rng.randint(max(4, nf // 3), nf + 1)
        sel = sorted(rng.choice(nf, n_sel, replace=False))
        Xs = StandardScaler().fit_transform(X_full[:, sel])
        try:
            pc = PCA(n_components=min(N_PC, n_sel), random_state=RANDOM_SEED)
            P = pc.fit_transform(Xs)
        except Exception:
            continue
        w = pc.explained_variance_ratio_
        w = w / w.sum()
        r = abs(np.corrcoef(P @ w, y)[0, 1])
        if r > best[0]:
            best = (r, sel)
        if (it + 1) % 5000 == 0:
            print(f'    [{it+1}/{n_iter}] best |r|={best[0]:.4f} ({time.time()-t0:.0f}s)')
    return best

feat_cols = [f'{base}_{c+1}' for c in range(N_MERGED)
             for base in ['Number'] + list(AGGREGATES.keys())]

for tag, include_out in [('MAIN(剔除极端值)', False), ('SENSITIVITY(含极端值)', True)]:
    print(f'\n{"="*64}\n  STEP D [{tag}]\n{"="*64}')
    df_delta = build_delta(all_org, include_out)
    valid_cols = [c for c in feat_cols if c in df_delta.columns
                  and df_delta[c].dropna().nunique() > 1]
    print(f'  Wells: {len(df_delta)}, valid delta features: {len(valid_cols)}')
    if include_out is False:
        df_delta.to_excel(os.path.join(OUT_DIR, 'Delta表_32孔_MedNext2.xlsx'), index=False)
        print('  Saved Delta表_32孔_MedNext2.xlsx')

    r, p, rho, F, y, wells = pca_r(df_delta, valid_cols)
    print(f'  Full-48 PCA: r={r:.4f} (p={p:.2e}), rho={rho:.4f}')

    print(f'  Random search ({N_SEARCH} iter, |r| objective):')
    best_r, best_sel = search_best(df_delta, valid_cols, N_SEARCH)
    print(f'  Best |r| = {best_r:.4f}, n_feat={len(best_sel)}')
    for i in best_sel:
        print(f'    {valid_cols[i]}')

    d = df_delta.dropna(subset=['ATP'])
    pd.DataFrame({'Well_ID': wells, 'Score_Full48': F, 'ATP': y}).to_excel(
        os.path.join(OUT_DIR, f'mednext2_scores_{"main" if not include_out else "sens"}.xlsx'),
        index=False)

print(f'\n[All Done] outputs in {OUT_DIR}')
