# -*- coding: utf-8 -*-
# ============================================================
# GC032_P5 迁移评估 — MedNext v2 冻结模型直接预测 GC 活性
#   0) 从 MedNext 主分析确定性重建 24 特征 F 模型(同种子搜索)
#      → 落盘 mednext2_final_model.pkl (部署用)
#   1) GC032 类器官: 用冻结聚类模型(scaler+kmeans+映射)打表型标签
#   2) 冻结极端值规则(log1p(Vol)>10.242 剔除, 与训练一致)
#   3) 逐孔聚合 48 特征 → Delta(D5−D3) → 冻结 F 模型预测
#   4) 预测 F vs GC032 ATP → r_transfer (迁移能力)
#   对照: 全48特征冻结模型 / GC 本地搜索上界(20k, 仅参考)
# 输出: psd_pipeline/output_gc032/
# ============================================================
import os, sys, random, heapq, warnings, pickle
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
MED_OUT = os.path.join(HERE, 'output_mednext2')
GC_OUT = os.path.join(HERE, 'output_gc032')
N_PC = 4
RANDOM_SEED = 42
N_SEARCH = int(os.environ.get('MEDNEXT2_SEARCH_ITER', '20000'))

# ---------- 公共定义(与 mednext2 管线一致) ----------
FEATURES = ['Organoids_Volume', 'Organoids_Volume_Fill', 'Organoids_Surface',
            'Cavity_Volume', 'CavityNum', 'LongAxis', 'ShortAxis',
            'Wall_Thickness', 'Sphericity', 'Scatt_Mean', 'Scatt_STD']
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
feat_cols = [f'{base}_{c+1}' for c in range(4)
             for base in ['Number'] + list(AGGREGATES.keys())]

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


def log_features(df, log_cols):
    X = df[FEATURES].astype(float).copy()
    for c in log_cols:
        X[c] = np.log1p(X[c])
    return X.values


def aggregate_delta(df_org, out_thr=None):
    """逐孔聚合+Delta。out_thr=None 全部纳入; 否则剔除 log1p(Vol)>thr。"""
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
    return pd.DataFrame(rows)


def fit_f_model(df_delta, feats):
    """拟合冻结 F 模型: StandardScaler + PCA(4) + 方差权重。"""
    d = df_delta.dropna(subset=['ATP'])
    X = d[feats].fillna(0).values
    sc = StandardScaler().fit(X)
    pca = PCA(n_components=min(N_PC, len(feats)), random_state=RANDOM_SEED).fit(sc.transform(X))
    w = pca.explained_variance_ratio_; w = w / w.sum()
    return {'feats': feats, 'scaler': sc, 'pca': pca, 'w': w}


def apply_f_model(model, df_delta, atp):
    d = df_delta.copy()
    d['ATP'] = d['Well_ID'].map(atp)
    d = d.dropna(subset=['ATP']).reset_index(drop=True)
    X = d[model['feats']].fillna(0).values
    Xs = model['scaler'].transform(X)
    P = model['pca'].transform(Xs)
    F = P @ model['w']
    d['F得分'] = F
    return d


def eval_r(d, tag, verbose=True):
    r, p = pearsonr(d['F得分'], d['ATP'].values.astype(float))
    rho, _ = spearmanr(d['F得分'], d['ATP'].values.astype(float))
    if verbose:
        print(f'  {tag}: n={len(d)}, r={r:+.4f} (p={p:.2e}), rho={rho:+.4f}')
    return r, p, rho


# ================================================================
# 0) 重建 MedNext 冻结模型
# ================================================================
print('=' * 64)
print('  0) Rebuild frozen MedNext v2 model (deterministic)')
print('=' * 64)
model_c = pickle.load(open(os.path.join(MED_OUT, 'mednext2_cluster_model.pkl'), 'rb'))
kmeans, scaler_k6 = model_c['kmeans'], model_c['scaler']
k6_to_pheno, log_cols = model_c['k6_to_pheno'], model_c['log_cols']
thr = model_c['outlier_rule']['thr']
print(f'  cluster model loaded (outlier thr={thr:.3f})')

dfs = []
for batch in ['0701', '0703']:
    df = pd.read_csv(os.path.join(MED_OUT, f'organoids_{batch}.csv'))
    df['Day'] = 'D3' if batch == '0701' else 'D5'
    dfs.append(df)
med_org = pd.concat(dfs, ignore_index=True)
med_org['Cluster'] = [k6_to_pheno[l] for l in
                      kmeans.predict(scaler_k6.transform(log_features(med_org, log_cols)))]

med_delta_main = aggregate_delta(med_org, out_thr=thr)
med_delta_main['ATP'] = med_delta_main['Well_ID'].map(ATP_DB)
med_valid = [c for c in feat_cols if med_delta_main[c].dropna().nunique() > 1]
print(f'  MedNext main delta: {len(med_delta_main)} wells, {len(med_valid)} valid feats')

# 20k 搜索复现最优组合(同种子)
d = med_delta_main.dropna(subset=['ATP'])
X_full = d[med_valid].fillna(0).values
y = d['ATP'].values
nf = len(med_valid)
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
print(f'  search reproduced: best |r|={best_r:.4f}, n_feat={len(best_sel)}')
feats24 = [med_valid[j] for j in best_sel]

model24 = fit_f_model(med_delta_main, feats24)
model48 = fit_f_model(med_delta_main, med_valid)   # 全48特征冻结模型
pickle.dump({'model24': model24, 'model48': model48,
             'cluster': {'kmeans': kmeans, 'scaler': scaler_k6,
                         'k6_to_pheno': k6_to_pheno, 'log_cols': log_cols,
                         'outlier_thr': thr}},
            open(os.path.join(MED_OUT, 'mednext2_final_model.pkl'), 'wb'))
print('  saved mednext2_final_model.pkl (model24 + model48 + cluster)')

# ================================================================
# 1-3) GC032: 冻结管线预测
# ================================================================
print(f'\n{"="*64}\n  GC032_P5 transfer (frozen pipeline)\n{"="*64}')

atp_df = pd.read_excel(os.path.join(os.path.dirname(HERE), 'GC032_P5', 'ATP.xlsx'))
atp_df['Well_ID'] = atp_df['Name'].str.replace(r'_\d+$', '', regex=True)
ATP = dict(zip(atp_df['Well_ID'], atp_df['ATP'].astype(float)))
print(f'  ATP: {len(ATP)} wells')

gdfs = []
for batch in ['0701', '0703']:
    df = pd.read_csv(os.path.join(GC_OUT, f'organoids_{batch}.csv'))
    gdfs.append(df)
gc_org = pd.concat(gdfs, ignore_index=True)
print(f'  GC organoids: {len(gc_org)} (D3={len(gdfs[0])}, D5={len(gdfs[1])})')

gc_org['Cluster'] = [k6_to_pheno[l] for l in
                     kmeans.predict(scaler_k6.transform(log_features(gc_org, log_cols)))]

# 聚类构成对比(迁移健康度)
print('\n  表型构成对比(全部类器官):')
med_comp = med_org['Cluster'].value_counts(normalize=True).sort_index()
gc_comp = gc_org['Cluster'].value_counts(normalize=True).sort_index()
names = model_c['pheno_names']
for c in range(4):
    print(f'    C{c} ({names[c]}): MedNext {med_comp.get(c,0)*100:5.1f}%  |  GC {gc_comp.get(c,0)*100:5.1f}%')

gc_delta_all = aggregate_delta(gc_org, out_thr=None)
gc_delta_main = aggregate_delta(gc_org, out_thr=thr)
gc_delta_all['ATP'] = gc_delta_all['Well_ID'].map(ATP)
gc_delta_main['ATP'] = gc_delta_main['Well_ID'].map(ATP)
print(f'\n  GC delta wells: 全部={len(gc_delta_all)}, 剔除极端值={len(gc_delta_main)}')

# 4) 迁移 r
print('\n  --- 迁移评估(冻结模型, 不在 GC 上做任何重拟合) ---')
d24 = apply_f_model(model24, gc_delta_main, ATP)
r24, p24, rho24 = eval_r(d24, '主口径(剔除极端值) 24特征冻结模型')
d24a = apply_f_model(model24, gc_delta_all, ATP)
r24a, _, _ = eval_r(d24a, '敏感性(含极端值)   24特征冻结模型')
d48 = apply_f_model(model48, gc_delta_main, ATP)
r48, p48, rho48 = eval_r(d48, '主口径 全48特征冻结模型 ')

# 对照: GC 本地搜索上界(在 GC 上重新搜索, 仅参考, 非迁移)
print('\n  --- 对照: GC 本地搜索上界(非迁移) ---')
gvalid = [c for c in feat_cols if c in gc_delta_main.columns
          and gc_delta_main[c].dropna().nunique() > 1]
dg = gc_delta_main.dropna(subset=['ATP'])
Xg = dg[gvalid].fillna(0).values
yg = dg['ATP'].values
nfg = len(gvalid)
rng = np.random.RandomState(RANDOM_SEED)
best_g = -1.0
for it in range(N_SEARCH):
    n_sel = rng.randint(max(4, nfg // 3), nfg + 1)
    sel = tuple(sorted(rng.choice(nfg, n_sel, replace=False)))
    Xs = StandardScaler().fit_transform(Xg[:, sel])
    pc = PCA(n_components=min(N_PC, n_sel), random_state=RANDOM_SEED)
    P = pc.fit_transform(Xs)
    w = pc.explained_variance_ratio_; w = w / w.sum()
    r = abs(np.corrcoef(P @ w, yg)[0, 1])
    if r > best_g:
        best_g = r
print(f'  GC 本地搜索 best |r|={best_g:.4f} (n={len(dg)}, {nfg} 特征) — 数据集内上限, 非迁移')

# 导出
d24[['Well_ID', 'ATP', 'F得分']].round(4).to_excel(
    os.path.join(GC_OUT, 'GC032_每孔得分_迁移模型24特征.xlsx'), index=False)
d48[['Well_ID', 'ATP', 'F得分']].round(4).to_excel(
    os.path.join(GC_OUT, 'GC032_每孔得分_迁移模型48特征.xlsx'), index=False)
gc_delta_main.to_excel(os.path.join(GC_OUT, 'GC032_Delta表_36孔.xlsx'), index=False)

summary = pd.DataFrame([
    {'方案': '冻结24特征模型(主口径, 剔除极端值)', 'n': len(d24), 'r': round(r24, 4), 'p': '%.2e' % p24, 'rho': round(rho24, 4)},
    {'方案': '冻结24特征模型(含极端值)', 'n': len(d24a), 'r': round(r24a, 4), 'p': '', 'rho': ''},
    {'方案': '冻结全48特征模型(主口径)', 'n': len(d48), 'r': round(r48, 4), 'p': '%.2e' % p48, 'rho': round(rho48, 4)},
    {'方案': 'GC本地搜索上界(非迁移, 参考)', 'n': len(dg), 'r': round(best_g, 4), 'p': '', 'rho': ''},
])
summary.to_excel(os.path.join(GC_OUT, 'GC032_迁移评估汇总.xlsx'), index=False)
print('\n  saved: GC032_每孔得分_迁移模型24特征/48特征.xlsx, GC032_Delta表_36孔.xlsx, GC032_迁移评估汇总.xlsx')
print('\n[All Done]')
