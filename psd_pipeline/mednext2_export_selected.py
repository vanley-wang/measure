# -*- coding: utf-8 -*-
# ============================================================
# MedNext v2 — 补充导出
#   1) 20k 随机搜索 TOP100 组合排行榜(按 |r| 降序落盘)
#   2) 最优组合(筛选特征后)的逐孔得分表 + 特征值/载荷/β
#   3) 手工 14 特征规则(Spearman 排序, 每簇≤4)套用到 MedNext v2
#      + ICC 手工模型 14 特征直接迁移对照
# 复用 output_mednext2/mednext2_cluster_model.pkl, 与 stepBCD 同种子可复现
# ============================================================
import os, sys, random, heapq, warnings, pickle
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.environ.get('MEDNEXT2_OUT_DIR', os.path.join(HERE, 'output_mednext2'))
N_PC = 4
RANDOM_SEED = 42
N_SEARCH = int(os.environ.get('MEDNEXT2_SEARCH_ITER', '20000'))
TOPK = 100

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

# ---------- 重建逐类器官标签(与 stepBCD 完全一致) ----------
model = pickle.load(open(os.path.join(OUT_DIR, 'mednext2_cluster_model.pkl'), 'rb'))
kmeans, scaler_k6 = model['kmeans'], model['scaler']
k6_to_pheno = model['k6_to_pheno']
mu, sd, thr = model['outlier_rule']['mean'], model['outlier_rule']['sd'], model['outlier_rule']['thr']

FEATURES = ['Organoids_Volume', 'Organoids_Volume_Fill', 'Organoids_Surface',
            'Cavity_Volume', 'CavityNum', 'LongAxis', 'ShortAxis',
            'Wall_Thickness', 'Sphericity', 'Scatt_Mean', 'Scatt_STD']
LOG_COLS = model['log_cols']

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

dfs = []
for batch, day in [('FXN_0701', 'D3'), ('FXN_0703', 'D5')]:
    df = pd.read_csv(os.path.join(OUT_DIR, f'organoids_{batch[4:]}.csv'))
    df['Day'] = day
    dfs.append(df)
all_org = pd.concat(dfs, ignore_index=True)
lv = np.log1p(all_org['Organoids_Volume'].values.astype(float))
all_org['IsOutlier'] = lv > thr

def log_features(df):
    X = df[FEATURES].astype(float).copy()
    for c in LOG_COLS:
        X[c] = np.log1p(X[c])
    return X.values

all_org['Cluster'] = [k6_to_pheno[l] for l in
                      kmeans.predict(scaler_k6.transform(log_features(all_org)))]

def build_delta(include_outliers):
    use = all_org if include_outliers else all_org[~all_org['IsOutlier']]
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
    df['ATP'] = df['Well_ID'].map(ATP_DB)
    return df

feat_cols = [f'{base}_{c+1}' for c in range(4)
             for base in ['Number'] + list(AGGREGATES.keys())]

def cluster_of(name):
    return int(name.rsplit('_', 1)[1])

def fit_pca(df_delta, feats):
    d = df_delta.dropna(subset=['ATP'])
    X = d[feats].fillna(0).values
    y = d['ATP'].values
    sc = StandardScaler(); Xs = sc.fit_transform(X)
    pca = PCA(n_components=min(N_PC, len(feats)), random_state=RANDOM_SEED)
    P = pca.fit_transform(Xs)
    w = pca.explained_variance_ratio_; w = w / w.sum()
    F = P @ w
    r, p = pearsonr(F, y)
    rho, _ = spearmanr(F, y)
    return d, X, y, sc, pca, w, F, r, p, rho

def run_search(df_delta, tag):
    """与 stepBCD 同种子同循环; 额外维护 TOPK 堆。返回 (best_r, best_sel, top列表)。"""
    d = df_delta.dropna(subset=['ATP'])
    valid = [c for c in feat_cols if c in df_delta.columns
             and df_delta[c].dropna().nunique() > 1]
    X_full = d[valid].fillna(0).values
    y = d['ATP'].values
    nf = len(valid)
    rng = np.random.RandomState(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    heap = []   # (|r|, it, sel_tuple)
    best_r, best_sel = -1.0, None
    for it in range(N_SEARCH):
        n_sel = rng.randint(max(4, nf // 3), nf + 1)
        sel = tuple(sorted(rng.choice(nf, n_sel, replace=False)))
        Xs = StandardScaler().fit_transform(X_full[:, sel])
        try:
            pc = PCA(n_components=min(N_PC, n_sel), random_state=RANDOM_SEED)
            P = pc.fit_transform(Xs)
        except Exception:
            continue
        w = pc.explained_variance_ratio_; w = w / w.sum()
        r = abs(np.corrcoef(P @ w, y)[0, 1])
        if r > best_r:
            best_r, best_sel = r, sel
        item = (r, it, sel)
        if len(heap) < TOPK:
            heapq.heappush(heap, item)
        elif r > heap[0][0]:
            heapq.heapreplace(heap, item)
    top = sorted(heap, key=lambda t: -t[0])
    return best_r, best_sel, top, valid, d, y

def export_search(df_delta, tag):
    print(f'\n===== 搜索 + 导出 [{tag}] =====')
    best_r, best_sel, top, valid, d, y = run_search(df_delta, tag)
    print(f'  best |r| = {best_r:.4f} ({len(best_sel)} 特征)')

    df_top = pd.DataFrame([{
        '排名': i + 1, '|r|': round(r, 4), '特征数': len(sel),
        '特征组合': ' + '.join(valid[j] for j in sel)
    } for i, (r, it, sel) in enumerate(top)])
    p1 = os.path.join(OUT_DIR, f'搜索组合排行_TOP100_{tag}.xlsx')
    df_top.to_excel(p1, index=False)
    print(f'  saved: {os.path.basename(p1)}')

    # 最优组合明细: 逐孔得分 + 特征值 + 载荷 + β
    feats = [valid[j] for j in best_sel]
    d2, X, yy, sc, pca, w, F, r, p, rho = fit_pca(df_delta, feats)
    beta = pca.components_.T * w
    df_score = pd.DataFrame({'Well_ID': d2['Well_ID'].values, 'ATP': yy,
                             'F得分': np.round(F, 4)})
    for k, f in enumerate(feats):
        df_score[f] = np.round(X[:, k], 4)
    df_eig = pd.DataFrame({'主成分': [f'PCA{i+1}' for i in range(len(w))],
                           '特征值': np.round(pca.explained_variance_, 3),
                           '方差贡献率(%)': np.round(pca.explained_variance_ratio_ * 100, 2),
                           '归一化权重w': np.round(w, 4)})
    df_load = pd.DataFrame(pca.components_.T, index=feats,
                           columns=[f'PCA{i+1}' for i in range(len(w))]).round(4)
    df_load.index.name = 'Delta特征'
    df_beta = pd.DataFrame({'Delta特征': feats,
                            'F公式系数β': np.round(beta.sum(axis=1), 6)}
                           ).sort_values('F公式系数β', key=abs, ascending=False)
    p2 = os.path.join(OUT_DIR, f'每孔得分_筛选特征_{tag}.xlsx')
    with pd.ExcelWriter(p2, engine='openpyxl') as xw:
        df_score.to_excel(xw, '每孔得分', index=False)
        df_eig.to_excel(xw, '特征值与权重', index=False)
        df_load.to_excel(xw, '载荷矩阵')
        df_beta.to_excel(xw, 'F公式系数', index=False)
    print(f'  saved: {os.path.basename(p2)}  (r={r:.4f}, p={p:.2e}, rho={rho:.4f})')
    return df_delta

# ---------- 1) & 2) 搜索排行榜 + 筛选特征得分 ----------
df_main = build_delta(include_outliers=False)
df_sens = build_delta(include_outliers=True)
export_search(df_main, 'main_剔除极端值')
export_search(df_sens, 'sens_含极端值')

# ---------- 3) 手工 14 特征规则 (Spearman 排序, 每簇≤4) ----------
print('\n===== 手工 14 特征规则 (MedNext v2) =====')
def manual_rule(df_delta, tag, n=14, cap=4):
    d = df_delta.dropna(subset=['ATP'])
    valid = [c for c in feat_cols if c in df_delta.columns
             and df_delta[c].dropna().nunique() > 1]
    y = d['ATP'].values
    single = {}
    for f in valid:
        x = d[f].fillna(0).values
        if np.std(x) > 0:
            single[f] = abs(spearmanr(x, y)[0])
    rank = sorted(single, key=single.get, reverse=True)
    cnt, out = {}, []
    for f in rank:
        cl = cluster_of(f)
        if cnt.get(cl, 0) >= cap:
            continue
        out.append(f)
        cnt[cl] = cnt.get(cl, 0) + 1
        if len(out) == n:
            break
    d2, X, yy, sc, pca, w, F, r, p, rho = fit_pca(df_delta, out)
    beta = pca.components_.T * w
    df_rank = pd.DataFrame({'排名': range(1, len(rank) + 1), 'Delta特征': rank,
                            '单特征Spearman|ρ|': [round(single[f], 4) for f in rank],
                            '入选14特征': ['是' if f in out else '否' for f in rank]})
    df_eig = pd.DataFrame({'主成分': [f'PCA{i+1}' for i in range(len(w))],
                           '特征值': np.round(pca.explained_variance_, 3),
                           '方差贡献率(%)': np.round(pca.explained_variance_ratio_ * 100, 2),
                           '归一化权重w': np.round(w, 4)})
    df_load = pd.DataFrame(pca.components_.T, index=out,
                           columns=[f'PCA{i+1}' for i in range(len(w))]).round(4)
    df_load.index.name = 'Delta特征'
    df_beta = pd.DataFrame({'Delta特征': out,
                            'F公式系数β': np.round(beta.sum(axis=1), 6)}
                           ).sort_values('F公式系数β', key=abs, ascending=False)
    df_score = pd.DataFrame({'Well_ID': d2['Well_ID'].values, 'ATP': yy,
                             'F得分': np.round(F, 4)})
    pth = os.path.join(OUT_DIR, f'Delta_手工特征模型_MedNext2_{tag}.xlsx')
    with pd.ExcelWriter(pth, engine='openpyxl') as xw:
        df_rank.to_excel(xw, '特征排序与入选', index=False)
        df_eig.to_excel(xw, '特征值与权重', index=False)
        df_load.to_excel(xw, '载荷矩阵')
        df_beta.to_excel(xw, 'F公式系数', index=False)
        df_score.to_excel(xw, '每孔得分', index=False)
    print(f'  [{tag}] 14特征: {out}')
    print(f'  [{tag}] r={r:.4f} (p={p:.2e}), rho={rho:.4f} -> {os.path.basename(pth)}')
    return out, r

feats_med, r_med = manual_rule(df_main, 'main_剔除极端值')
feats_med_s, r_med_s = manual_rule(df_sens, 'sens_含极端值')

# ---------- ICC 手工模型 14 特征直接迁移对照 ----------
icc_feats_path = os.path.join(HERE, 'output', 'Delta_手工特征模型.xlsx')
if os.path.exists(icc_feats_path):
    df_sel = pd.read_excel(icc_feats_path, '特征排序与入选')
    icc14 = df_sel.loc[df_sel['入选最终模型'] == '是', 'Delta特征'].tolist()
    ok = [f for f in icc14 if f in df_main.columns]
    print(f'\n===== ICC 手工 14 特征直接迁移到 MedNext v2 =====')
    print(f'  ICC14: {icc14}')
    d2, X, yy, sc, pca, w, F, r, p, rho = fit_pca(df_main, ok)
    print(f'  迁移 r={r:.4f} (p={p:.2e}), rho={rho:.4f}, 命中特征 {len(ok)}/{len(icc14)}')
    df_score = pd.DataFrame({'Well_ID': d2['Well_ID'].values, 'ATP': yy,
                             'F得分': np.round(F, 4)})
    for k, f in enumerate(ok):
        df_score[f] = np.round(X[:, k], 4)
    with pd.ExcelWriter(os.path.join(OUT_DIR, '每孔得分_ICC手工14特征迁移.xlsx'),
                        engine='openpyxl') as xw:
        df_score.to_excel(xw, '每孔得分', index=False)
    print('  saved: 每孔得分_ICC手工14特征迁移.xlsx')
else:
    print('\n[SKIP] 未找到 output/Delta_手工特征模型.xlsx, 跳过 ICC14 迁移对照')

print('\n[All Done]')
