# -*- coding: utf-8 -*-
# ============================================================
# GC032 本地自训练管线 (与 MedNext v2 同一套规则, 全部在 GC 上重拟合)
#   B: GC 自己的极端值规则 log1p(Vol) > mean+3SD (GC 池)
#   C: GC 联合 KMeans K6(log1p, clean) → ICC 论文参考中心最近邻匹配
#   D: 逐孔48特征 → Delta 36孔 → 全48 PCA r / 20k搜索 r / 手工14特征 r
#   最优模型的剔孔诊断 + LOO
# 输出: psd_pipeline/output_gc032/
# ============================================================
import os, random, warnings, pickle
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.stats import pearsonr, spearmanr
from scipy.spatial.distance import cdist

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
GC_OUT = os.path.join(HERE, 'output_gc032')
N_PC = 4
RANDOM_SEED = 42
N_SEARCH = int(os.environ.get('MEDNEXT2_SEARCH_ITER', '20000'))

ATP_DB = dict()  # GC ATP 从文件读
atp_df = pd.read_excel(os.path.join(os.path.dirname(HERE), 'GC032_P5', 'ATP.xlsx'))
atp_df['Well_ID'] = atp_df['Name'].str.replace(r'_\d+$', '', regex=True)
ATP = dict(zip(atp_df['Well_ID'], atp_df['ATP'].astype(float)))

FEATURES = ['Organoids_Volume', 'Organoids_Volume_Fill', 'Organoids_Surface',
            'Cavity_Volume', 'CavityNum', 'LongAxis', 'ShortAxis',
            'Wall_Thickness', 'Sphericity', 'Scatt_Mean', 'Scatt_STD']
LOG_COLS = ['Organoids_Volume', 'Organoids_Volume_Fill', 'Organoids_Surface',
            'Cavity_Volume', 'CavityNum', 'LongAxis', 'ShortAxis',
            'Scatt_Mean', 'Scatt_STD']
AGGREGATES = {
    'Cavity_Volume_All': ('sum', 'Cavity_Volume'),
    'Volume_Fill_Avg': ('mean', 'Organoids_Volume_Fill'),
    'Volume_Avg': ('mean', 'Organoids_Volume'),
    'Surface_Avg': ('mean', 'Organoids_Surface'),
    'Long_Axis_Avg': ('mean', 'LongAxis'),
    'Short_Axis_Avg': ('mean', 'ShortAxis'),
    'Cyst_Thick_Avg': ('mean', 'Wall_Thickness'),
    'Sphericity_Avg': ('mean', 'Sphericity'),
    'Scatt_Mean_Avg': ('mean', 'Scatt_Mean'),
    'Scatt_STD_Avg': ('mean', 'Scatt_STD'),
    'CavityNum_Avg': ('mean', 'CavityNum'),
}
feat_cols = [f'{base}_{c+1}' for c in range(4)
             for base in ['Number'] + list(AGGREGATES.keys())]


def log_features(df):
    X = df[FEATURES].astype(float).copy()
    for c in LOG_COLS:
        X[c] = np.log1p(X[c])
    return X.values


def aggregate_delta(df_org, out_thr=None):
    use = df_org if out_thr is None else df_org[np.log1p(df_org['Organoids_Volume'].astype(float)) <= out_thr]
    agg = {}
    for (well, day), g in use.groupby(['Well', 'Day']):
        rec = {}
        for c in range(4):
            sub = g[g['Cluster'] == c]
            n = len(sub)
            rec[f'Number_{c+1}'] = n
            for out_col, (aggf, src) in AGGREGATES.items():
                if n == 0:
                    rec[f'{out_col}_{c+1}'] = 0.0
                elif aggf == 'sum':
                    rec[f'{out_col}_{c+1}'] = float(sub[src].sum())
                else:
                    rec[f'{out_col}_{c+1}'] = float(sub[src].mean())
        agg[(well, day)] = rec
    rows = []
    for w in sorted(set(x for x, _ in agg)):
        if (w, 'D3') not in agg or (w, 'D5') not in agg:
            continue
        d5, d3 = agg[(w, 'D5')], agg[(w, 'D3')]
        rows.append({'Well_ID': w, **{k: d5[k] - d3[k] for k in sorted(d3)}})
    df = pd.DataFrame(rows)
    df['ATP'] = df['Well_ID'].map(ATP)
    return df


def fit_pca_F(df_delta, feats):
    d = df_delta.dropna(subset=['ATP'])
    X = d[feats].fillna(0).values
    y = d['ATP'].values.astype(float)
    sc = StandardScaler(); Xs = sc.fit_transform(X)
    pca = PCA(n_components=min(N_PC, len(feats)), random_state=RANDOM_SEED)
    P = pca.fit_transform(Xs)
    w = pca.explained_variance_ratio_; w = w / w.sum()
    F = P @ w
    r, p = pearsonr(F, y)
    rho, _ = spearmanr(F, y)
    return d, X, y, sc, pca, w, F, r, p, rho


# ================================================================
# B) GC 自己的极端值规则
# ================================================================
print('=' * 64)
print('  GC032 local pipeline (rules identical, everything refit on GC)')
print('=' * 64)
gdfs = []
for batch in ['0701', '0703']:
    df = pd.read_csv(os.path.join(GC_OUT, f'organoids_{batch}.csv'))
    gdfs.append(df)
gc_org = pd.concat(gdfs, ignore_index=True)
print(f'  GC organoids: {len(gc_org)}')

lv = np.log1p(gc_org['Organoids_Volume'].values.astype(float))
mu, sd = lv.mean(), lv.std()
thr_gc = mu + 3 * sd
gc_org['IsOutlier'] = lv > thr_gc
print(f'  GC outlier rule: log1p thr={thr_gc:.3f}, outliers={gc_org["IsOutlier"].sum()} '
      f'({gc_org["IsOutlier"].mean()*100:.2f}%)')

# ================================================================
# C) GC 自己的聚类 + 论文参考中心锚定
# ================================================================
clean = gc_org[~gc_org['IsOutlier']]
Xc = log_features(clean)
scaler_k6 = StandardScaler().fit(Xc)

# 表型命名: 完全复刻 GC 论文自己的方法 (src/04_clustering/train_gc_kmeans.py)
#   直接 K=4 → 散射最高簇=C3(高致密受损), 其余按体积降序 = C0大囊状/C1大实心/C2小实心
kmeans = KMeans(n_clusters=4, random_state=RANDOM_SEED, n_init=10, max_iter=300)
k4 = kmeans.fit_predict(scaler_k6.transform(Xc))
print(f'  GC K4 sizes: ' + ', '.join(f'{(k4==i).sum()}' for i in range(4)))

stat = clean[['Organoids_Volume_Fill', 'Scatt_Mean']].astype(float).copy()
stat['RawCluster'] = k4
cs = stat.groupby('RawCluster').mean()
raw_c3 = cs['Scatt_Mean'].idxmax()
rest = [c for c in cs.index if c != raw_c3]
rest_sorted = cs.loc[rest, 'Organoids_Volume_Fill'].sort_values(ascending=False)
raw_map = {raw_c3: 3}
for rank, c in enumerate(rest_sorted.index):
    raw_map[c] = rank
k6_to_pheno = np.array([raw_map[i] for i in range(4)])
print(f'  raw->phenotype: ' + ', '.join(
    f'raw{c}->C{k6_to_pheno[c]}(VolFill={cs.loc[c,"Organoids_Volume_Fill"]:.0f},Scatt={cs.loc[c,"Scatt_Mean"]:.0f})'
    for c in range(4)))

gc_org['Cluster'] = [k6_to_pheno[l] for l in
                     kmeans.predict(scaler_k6.transform(log_features(gc_org)))]
comp = gc_org['Cluster'].value_counts(normalize=True).sort_index()
print(f'  GC K4 组成: ' + ', '.join(f'C{c}:{comp.get(c,0)*100:.1f}%' for c in range(4)))

# ================================================================
# D) Delta + 三种本地模型
# ================================================================
delta = aggregate_delta(gc_org, out_thr=thr_gc)
delta.to_excel(os.path.join(GC_OUT, 'GC032_Delta表_36孔_本地聚类.xlsx'), index=False)
valid = [c for c in feat_cols if c in delta.columns and delta[c].dropna().nunique() > 1]
print(f'\n  Delta: {len(delta)} wells, {len(valid)} valid features')

_, _, _, _, _, _, _, r48, p48, rho48 = fit_pca_F(delta, valid)
print(f'  [1] 全{len(valid)}特征 PCA: r={r48:+.4f} (p={p48:.2e}), rho={rho48:+.4f}')

# 20k 搜索
d = delta.dropna(subset=['ATP'])
X_full = d[valid].fillna(0).values
y = d['ATP'].values.astype(float)
nf = len(valid)
rng = np.random.RandomState(RANDOM_SEED)
best_r, best_sel = -1.0, None
for it in range(N_SEARCH):
    n_sel = rng.randint(max(4, nf // 3), nf + 1)
    sel = tuple(sorted(rng.choice(nf, n_sel, replace=False)))
    Xs = StandardScaler().fit_transform(X_full[:, sel])
    pc = PCA(n_components=min(N_PC, n_sel), random_state=RANDOM_SEED)
    P = pc.fit_transform(Xs)
    w = pc.explained_variance_ratio_; w = w / w.sum()
    r = abs(np.corrcoef(P @ w, y)[0, 1])
    if r > best_r:
        best_r, best_sel = r, sel
print(f'  [2] 本地搜索 best |r|={best_r:.4f} ({len(best_sel)} 特征)')

# 手工 14 特征规则 (Spearman, 每簇≤4)
single = {}
for f in valid:
    x = d[f].fillna(0).values
    if np.std(x) > 0:
        single[f] = abs(spearmanr(x, y)[0])
rank = sorted(single, key=single.get, reverse=True)
cnt, out14 = {}, []
for f in rank:
    cl = int(f.rsplit('_', 1)[1])
    if cnt.get(cl, 0) >= 4:
        continue
    out14.append(f); cnt[cl] = cnt.get(cl, 0) + 1
    if len(out14) == 14:
        break
_, _, _, _, _, _, _, r14, p14, rho14 = fit_pca_F(delta, out14)
print(f'  [3] 手工14特征规则: r={r14:+.4f} (p={p14:.2e}), rho={rho14:+.4f}')
print(f'      14特征: {out14}')

# ================================================================
# 最优搜索模型的剔孔诊断 + LOO
# ================================================================
feats_best = [valid[j] for j in best_sel]
d2, X, yy, sc, pca, w, F, r_fin, p_fin, rho_fin = fit_pca_F(delta, feats_best)
b, a = np.polyfit(F, yy, 1)
resz = pd.Series(yy - (a + b * F), index=d2.index)
resz = (resz - resz.mean()) / resz.std()
print(f'\n  最优模型 r={r_fin:+.4f}; 残差最大孔:')
order = d2.loc[resz.abs().sort_values(ascending=False).index]
for _, row in order.head(8).iterrows():
    print(f'    {row["Well_ID"]:>4s}  ATP={row["ATP"]/1e4:>8.1f}万  F={F[row.name]:+.3f}  resid_z={resz[row.name]:+.2f}')
drop_order = order['Well_ID'].tolist()
print(f'\n  --- 剔除表现最差 k 孔(诊断) ---')
for k in [1, 2, 3, 4, 5, 6]:
    drop = drop_order[:k]
    m = ~d2['Well_ID'].isin(drop)
    rk, pk = pearsonr(F[m.values], yy[m.values])
    rhok, _ = spearmanr(F[m.values], yy[m.values])
    print(f'    剔除{k}孔 {drop}: n={int(m.sum())}, r={rk:+.4f} (p={pk:.2e}), rho={rhok:+.3f}')
print(f'\n  --- LOO 影响前6 ---')
infl = []
for i in range(len(yy)):
    m = np.ones(len(yy), bool); m[i] = False
    ri, _ = pearsonr(F[m], yy[m])
    infl.append((abs(r_fin - ri), d2['Well_ID'].values[i], ri))
infl.sort(reverse=True)
for dd, wname, ri in infl[:6]:
    print(f'    去掉{wname}: r {r_fin:+.4f} -> {ri:+.4f} (Δ{ri - r_fin:+.4f})')

# 导出
df_score = pd.DataFrame({'Well_ID': d2['Well_ID'].values, 'ATP': yy, 'F得分': np.round(F, 4)})
for k_, f_ in enumerate(feats_best):
    df_score[f_] = np.round(X[:, k_], 4)
df_score.to_excel(os.path.join(GC_OUT, 'GC032_每孔得分_本地搜索最优.xlsx'), index=False)
pd.DataFrame({'排名': range(1, len(rank) + 1), 'Delta特征': rank,
              '单特征Spearman|ρ|': [round(single[f], 4) for f in rank],
              '入选14特征': ['是' if f in out14 else '否' for f in rank]}).to_excel(
    os.path.join(GC_OUT, 'GC032_手工14特征_排序与入选.xlsx'), index=False)
summary = pd.DataFrame([
    {'方案': 'GC本地 全46特征PCA(剔除GC极端值)', 'r': round(r48, 4), 'p': '%.2e' % p48, 'rho': round(rho48, 4)},
    {'方案': f'GC本地 搜索最优({len(best_sel)}特征, 20k)', 'r': round(r_fin, 4), 'p': '%.2e' % p_fin, 'rho': round(rho_fin, 4)},
    {'方案': 'GC本地 手工14特征规则', 'r': round(r14, 4), 'p': '%.2e' % p14, 'rho': round(rho14, 4)},
    {'方案': '冻结MedNext模型迁移(对照, 不可用)', 'r': 0.3361, 'p': '4.5e-02', 'rho': -0.0474},
])
summary.to_excel(os.path.join(GC_OUT, 'GC032_本地训练汇总.xlsx'), index=False)
print('\n  saved: GC032_Delta表_36孔_本地聚类.xlsx, GC032_每孔得分_本地搜索最优.xlsx,')
print('         GC032_手工14特征_排序与入选.xlsx, GC032_本地训练汇总.xlsx')
print('[All Done]')
