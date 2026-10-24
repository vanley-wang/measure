# -*- coding: utf-8 -*-
# ============================================================
# Table 3 时序口径消融 (论文 §4.3, 2026-10-24):
#   Row 1  Endpoint F (Day 5)         — 静态, 无差分, PCA 在 D5 特征矩阵上拟合
#   Row 2  Score-level ΔF = F_D5-F_D3 — 每日特征各自 PCA 打分后作差 ([A]/论文口径:
#                                      per-session basis; 同时打印 single-basis 稳健性变体)
#   Row 3  Feature-level PSD (定版)   — 特征层面 Δ 后 Delta-PCA (复跑确认)
# 协议: 与 export_delta_scores.py 完全一致 —— 冻结 model/Kmeans-scatt.pickle 标签,
#   逐孔逐簇 48 特征, FXN 固定 16 特征(N_PC=5), GC032 20k 自动搜索(seed=42)。
# 输出: psd_pipeline/output_mednext2/Table3_temporal_ablation.xlsx + 控制台
# ============================================================
import os, pickle, warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
N_PC = 5
RANDOM_SEED = 42
N_SEARCH = int(os.environ.get('MEDNEXT2_SEARCH_ITER', '20000'))

FXN_FIXED_FEATS = ['Number_1', 'Fill_Volume_Avg_1', 'Long_Axis_Avg_1', 'Cyst_Thick_Avg_1',
                   'Scatt_STD_Avg_1', 'Long_Axis_Avg_2', 'Cyst_Thick_Avg_2', 'Number_3',
                   'Surface_Avg_3', 'Cavity_Volume_All_3', 'Long_Axis_Avg_3', 'Sphericity_Avg_3',
                   'Scatt_STD_Avg_3', 'Cavity_Volume_All_4', 'Scatt_Mean_Avg_4', 'CavityNum_Avg_4']

RAW11 = ['Organoids_Volume', 'Organoids_Volume_Fill', 'Organoids_Surface',
         'Cavity_Volume', 'CavityNum', 'LongAxis', 'ShortAxis',
         'Wall_Thickness', 'Sphericity', 'Scatt_Mean', 'Scatt_STD']

BASES = [('Number', None), ('Fill_Volume_Avg', 'Organoids_Volume_Fill'),
         ('Surface_Avg', 'Organoids_Surface'), ('Cavity_Volume_All', 'Cavity_Volume'),
         ('Long_Axis_Avg', 'LongAxis'), ('Short_Axis_Avg', 'ShortAxis'),
         ('Cyst_Thick_Avg', 'Wall_Thickness'), ('Sphericity_Avg', 'Sphericity'),
         ('Scatt_Mean_Avg', 'Scatt_Mean'), ('Scatt_STD_Avg', 'Scatt_STD'),
         ('CavityNum_Avg', 'CavityNum')]
FEATS48 = [f'{base}_{c+1}' for c in range(4) for base, _ in BASES]

ATP_FXN = {
    'B10': 601300, 'B11': 11180000, 'B2': 5391000, 'B3': 6538000,
    'B4': 7103000, 'B5': 511900, 'B6': 404500, 'B7': 403900,
    'B8': 312700, 'B9': 140300, 'C10': 211800, 'C11': 13930000,
    'C2': 6336000, 'C3': 8336000, 'C4': 6800000, 'C5': 330900,
    'C6': 238900, 'C7': 682100, 'C8': 211300, 'C9': 465900,
    'D11': 11240000, 'E11': 14700000, 'F10': 21910000, 'F11': 11180000,
    'F2': 18240000, 'F3': 14110000, 'F4': 13740000, 'F5': 17250000,
    'F6': 20320000, 'F7': 20000000, 'F8': 17170000, 'F9': 15830000,
}


def load_frozen_model():
    with open(os.path.join(ROOT, 'model', 'Kmeans-scatt.pickle'), 'rb') as f:
        pkg = pickle.load(f)
    return pkg['kmeans'], pkg['scaler'], pkg['raw_to_final']


def label_organoids(df, kmeans, scaler, raw_to_final):
    X = df[RAW11].fillna(0).astype(float).values
    raw = kmeans.predict(scaler.transform(X))
    return np.array([raw_to_final[r] for r in raw])


def day_tables(df_org, atp_map):
    """逐孔逐簇统计, 不做差分: 返回 (per-day 表 df_day, Delta 表 dl)"""
    agg = {}
    for (well, day), g in df_org.groupby(['Well', 'Day']):
        rec = {}
        for c in range(4):
            sub = g[g['Cluster'] == c]
            n = len(sub)
            for base, src in BASES:
                k = f'{base}_{c+1}'
                if n == 0:
                    rec[k] = 0.0
                elif base == 'Number':
                    rec[k] = n
                elif base == 'Cavity_Volume_All':
                    rec[k] = float(sub[src].sum())
                else:
                    rec[k] = float(sub[src].astype(float).mean())
        agg[(well, day)] = rec
    rows_day, rows_dl = [], []
    wells = sorted(set(x for x, _ in agg))
    for w in wells:
        if (w, 'D3') in agg and (w, 'D5') in agg:
            rows_day.append({'Well_ID': w, 'Day': 'D3', **agg[(w, 'D3')]})
            rows_day.append({'Well_ID': w, 'Day': 'D5', **agg[(w, 'D5')]})
            rows_dl.append({'Well_ID': w, **{k: agg[(w, 'D5')][k] - agg[(w, 'D3')][k]
                                             for k in agg[(w, 'D3')]}})
    df_day = pd.DataFrame(rows_day)
    dl = pd.DataFrame(rows_dl)
    dl['ATP'] = dl['Well_ID'].map(atp_map)
    df_day = df_day[df_day['Well_ID'].isin(dl['Well_ID'])].reset_index(drop=True)
    return df_day, dl


def pca_score(X, n_pc=N_PC):
    Xs = StandardScaler().fit_transform(X)
    pc = PCA(n_components=min(n_pc, Xs.shape[1]), random_state=RANDOM_SEED).fit(Xs)
    w = pc.explained_variance_ratio_.copy(); w /= w.sum()
    return pc.transform(Xs) @ w


def search_best(X, y):
    nf = X.shape[1]
    rng = np.random.RandomState(RANDOM_SEED)
    best_r, best_sel = -1.0, None
    for _ in range(N_SEARCH):
        n_sel = rng.randint(max(4, nf // 3), nf + 1)
        sel = tuple(sorted(rng.choice(nf, n_sel, replace=False)))
        r = abs(np.corrcoef(pca_score(X[:, sel]), y)[0, 1])
        if r > best_r:
            best_r, best_sel = r, sel
    return best_sel, best_r


def run(tag, df_org, atp_map, fixed_feats=None):
    kmeans, scaler, raw_to_final = load_frozen_model()
    df = df_org.copy()
    df['Cluster'] = label_organoids(df, kmeans, scaler, raw_to_final)
    df_day, dl = day_tables(df, atp_map)
    d = dl.dropna(subset=['ATP']).reset_index(drop=True)
    y = d['ATP'].values.astype(float)
    feats = [c for c in FEATS48 if c in d.columns and d[c].nunique() > 1]
    wells = d['Well_ID'].tolist()
    print(f'\n{"="*64}\n  {tag}: {len(d)} wells, {len(feats)} valid features')

    # 每日特征矩阵 (与 dl 同孔序)
    dd = df_day.set_index(['Well_ID', 'Day'])
    XD3 = dd.loc[[(w, 'D3') for w in wells], feats].fillna(0).values.astype(float)
    XD5 = dd.loc[[(w, 'D5') for w in wells], feats].fillna(0).values.astype(float)
    XDL = d[feats].fillna(0).values.astype(float)

    if fixed_feats is not None:
        idx = [feats.index(f) for f in fixed_feats]
        sel_note = f'fixed {len(idx)} feats'
        sel_D3, sel_D5, sel_DL, sel_pooled = idx, idx, idx, idx
    else:
        # 三个口径各自 20k 搜索 (seed 相同, 各自的 X)
        sel_D3, _ = search_best(XD3, y)
        sel_D5, _ = search_best(XD5, y)
        sel_DL, _ = search_best(XDL, y)
        # score-level per-session: 用 D5 搜索所得子集 (终点日主导表型), 两天同子集
        sel_pooled = sel_D5
        sel_note = f'auto-search x3 (seed={RANDOM_SEED}, {N_SEARCH} iter)'

    res = {}

    # ---- Row 1: Endpoint F (Day 5, static) ----
    F5 = pca_score(XD5[:, sel_D5])
    r, p = pearsonr(F5, y); rho, _ = spearmanr(F5, y)
    res['Endpoint F (Day5)'] = (r, p, rho)
    print(f'  [Row1] Endpoint F(D5), {len(sel_D5)} feats: r={r:+.4f} (p={p:.2e}), rho={rho:+.4f}')

    # ---- Row 2: Score-level ΔF ----
    # (a) per-session basis (论文口径): 每日各自 fit scaler+PCA
    F5a = pca_score(XD5[:, sel_pooled])
    F3a = pca_score(XD3[:, sel_pooled])
    dF = F5a - F3a
    r, p = pearsonr(dF, y); rho, _ = spearmanr(dF, y)
    res['ΔF per-session basis'] = (r, p, rho)
    print(f'  [Row2a] ΔF per-session basis, {len(sel_pooled)} feats: r={r:+.4f} (p={p:.2e}), rho={rho:+.4f}')
    # (b) single basis (稳健性变体): 合并两天 fit, 同基打分
    Xp = np.vstack([XD3[:, sel_pooled], XD5[:, sel_pooled]])
    Xps = StandardScaler().fit_transform(Xp)
    pc = PCA(n_components=min(N_PC, Xps.shape[1]), random_state=RANDOM_SEED).fit(Xps)
    w = pc.explained_variance_ratio_.copy(); w /= w.sum()
    Fs = pc.transform(Xps) @ w
    dFb = Fs[len(wells):] - Fs[:len(wells)]
    r, p = pearsonr(dFb, y); rho, _ = spearmanr(dFb, y)
    res['ΔF single basis'] = (r, p, rho)
    print(f'  [Row2b] ΔF single basis (robustness): r={r:+.4f} (p={p:.2e}), rho={rho:+.4f}')

    # ---- Row 3: Feature-level PSD (确认定版) ----
    FPS = pca_score(XDL[:, sel_DL])
    r, p = pearsonr(FPS, y); rho, _ = spearmanr(FPS, y)
    res['PSD (feature-level)'] = (r, p, rho)
    print(f'  [Row3] PSD feature-level, {len(sel_DL)} feats: r={r:+.4f} (p={p:.2e}), rho={rho:+.4f}')

    print(f'  ({sel_note})')
    return res


# ================================================================
# A) MedNext_FXN_2023 (固定 16 特征)
# ================================================================
md = pd.concat([pd.read_csv(os.path.join(HERE, 'output_mednext2', 'organoids_0701.csv')),
                pd.read_csv(os.path.join(HERE, 'output_mednext2', 'organoids_0703.csv'))],
               ignore_index=True)
md['Day'] = np.where(md['Batch'].str.endswith('0701'), 'D3', 'D5')
res_fxn = run('MedNext_FXN_2023', md, ATP_FXN, fixed_feats=FXN_FIXED_FEATS)

# ================================================================
# B) GC032 (20k 自动搜索, 与定版同协议)
# ================================================================
atp_df = pd.read_excel(os.path.join(ROOT, 'GC032_P5', 'ATP.xlsx'))
atp_df['Well_ID'] = atp_df['Name'].str.replace(r'_\d+$', '', regex=True)
ATP_GC = dict(zip(atp_df['Well_ID'], atp_df['ATP'].astype(float)))
gc = pd.concat([pd.read_csv(os.path.join(HERE, 'output_gc032', 'organoids_0701.csv')),
                pd.read_csv(os.path.join(HERE, 'output_gc032', 'organoids_0703.csv'))],
               ignore_index=True)
gc['Day'] = np.where(gc['Index'].str.contains('_0701_'), 'D3', 'D5')
res_gc = run('GC032', gc, ATP_GC, fixed_feats=None)

# ================================================================
# 导出 Excel
# ================================================================
rows = []
for cohort, res in [('icaritin (FXN, 24 wells)', res_fxn), ('combination (GC032, 36 wells)', res_gc)]:
    for k, (r, p, rho) in res.items():
        rows.append({'Cohort': cohort, 'Formulation': k,
                     'Pearson r': round(r, 4), 'p': p, 'Spearman rho': round(rho, 4),
                     '|r|': round(abs(r), 4)})
out = pd.DataFrame(rows)
out_xlsx = os.path.join(HERE, 'output_mednext2', 'Table3_temporal_ablation.xlsx')
out.to_excel(out_xlsx, index=False)
print(f'\n[Done] saved: {os.path.relpath(out_xlsx, ROOT)}')
print(out.to_string(index=False))
