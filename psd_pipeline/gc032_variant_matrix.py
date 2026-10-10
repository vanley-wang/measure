# -*- coding: utf-8 -*-
# 变体矩阵: 在 GC 原分割上拆解 ΔF vs Delta-PCA / log1p / 冻结 vs 自训练
import os, glob, warnings
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.stats import pearsonr, spearmanr
warnings.filterwarnings('ignore')

ROOT = os.path.abspath('.')
ICC_DIR = os.path.join(ROOT, 'Data', 'FXN_2023_new（ICC）')
GC_DIR = os.path.join(ROOT, 'Data', 'FXN_2023_new（GC）')
ATP_DB = {'B10': 601300, 'B11': 11180000, 'B2': 5391000, 'B3': 6538000, 'B4': 7103000,
          'B5': 511900, 'B6': 404500, 'B7': 403900, 'B8': 312700, 'B9': 140300,
          'C10': 211800, 'C11': 13930000, 'C2': 6336000, 'C3': 8336000, 'C4': 6800000,
          'C5': 330900, 'C6': 238900, 'C7': 682100, 'C8': 211300, 'C9': 465900,
          'D11': 11240000, 'E11': 14700000, 'F10': 21910000, 'F11': 11180000,
          'F2': 18240000, 'F3': 14110000, 'F4': 13740000, 'F5': 17250000,
          'F6': 20320000, 'F7': 20000000, 'F8': 17170000, 'F9': 15830000}


def load_dir(root, folder, day):
    frames = []
    for f in sorted(glob.glob(os.path.join(root, folder, 'measure_excel', '*.xlsx'))):
        well = os.path.basename(f).split('_')[0]
        df = pd.read_excel(f)
        mf = os.path.join(root, folder, 'cluster_merge', os.path.basename(f))
        df['Cluster'] = pd.read_excel(mf)['Cluster'].values if os.path.exists(mf) else 0
        df['Well'] = well
        df['Day'] = day
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


icc = pd.concat([load_dir(ICC_DIR, 'FXN_20230701', 'D3'), load_dir(ICC_DIR, 'FXN_20230703', 'D5')], ignore_index=True)
icc = icc[icc['Well'].isin(ATP_DB)]
gc = pd.concat([load_dir(GC_DIR, 'FXN_20230701', 'D3'), load_dir(GC_DIR, 'FXN_20230703', 'D5')], ignore_index=True)
atp_df = pd.read_excel(os.path.join(ROOT, 'GC032_P5', 'ATP.xlsx'))
atp_df['Well_ID'] = atp_df['Name'].str.replace(r'_\d+$', '', regex=True)
ATP_GC = dict(zip(atp_df['Well_ID'], atp_df['ATP'].astype(float)))

BASES = [('Number', 'size'), ('Fill_Volume_Avg', 'Organoids_Volume_Fill'),
         ('Surface_Avg', 'Organoids_Surface'), ('Cavity_Volume_All', 'Cavity_Volume'),
         ('Long_Axis_Avg', 'LongAxis'), ('Short_Axis_Avg', 'ShortAxis'),
         ('Cyst_Thick_Avg', 'Wall_Thickness'), ('Sphericity_Avg', 'Sphericity'),
         ('Scatt_Mean_Avg', 'Scatt_Mean'), ('Scatt_STD_Avg', 'Scatt_STD'),
         ('CavityNum_Avg', 'CavityNum')]


def wd_table(df):
    agg = {}
    for (well, day), g in df.groupby(['Well', 'Day']):
        rec = {}
        for c in range(4):
            sub = g[g['Cluster'] == c]
            n = len(sub)
            for base, src in BASES:
                k = f'{base}_{c+1}'
                if base == 'Number':
                    rec[k] = n
                elif base == 'Cavity_Volume_All':
                    rec[k] = float(sub[src].sum()) if n else 0.0
                else:
                    rec[k] = float(sub[src].astype(float).mean()) if n else 0.0
        agg[(well, day)] = rec
    rows = []
    for w in sorted(set(x for x, _ in agg)):
        if (w, 'D3') in agg and (w, 'D5') in agg:
            rows.append({'Well_ID': w, 'Day': 'D3', **agg[(w, 'D3')]})
            rows.append({'Well_ID': w, 'Day': 'D5', **agg[(w, 'D5')]})
    return pd.DataFrame(rows)


def dF_score(wd_train, wd_test, feats, n_pc=4, log=False):
    tr = wd_train.copy()
    if log:
        for c in feats:
            if not c.startswith(('Number', 'Sphericity', 'CavityNum')):
                tr[c] = np.log1p(tr[c].clip(lower=0))
    Xtr = tr[feats].fillna(0).values
    sc = StandardScaler().fit(Xtr)
    pc = PCA(n_components=n_pc, random_state=42).fit(sc.transform(Xtr))
    w = pc.explained_variance_ratio_
    w = w / w.sum()
    te = wd_test.copy()
    if log:
        for c in feats:
            if not c.startswith(('Number', 'Sphericity', 'CavityNum')):
                te[c] = np.log1p(te[c].clip(lower=0))
    F = pc.transform(sc.transform(te[feats].fillna(0).values)) @ w
    t = te[['Well_ID', 'Day']].copy()
    t['F'] = F
    p = t.pivot(index='Well_ID', columns='Day', values='F')
    return p['D5'] - p['D3']


def delta_pca(dl, feats, log=False, n_pc=4):
    X = dl[feats].fillna(0).values.copy()
    if log:
        X = np.sign(X) * np.log1p(np.abs(X))
    Xs = StandardScaler().fit_transform(X)
    pc = PCA(n_components=n_pc, random_state=42).fit(Xs)
    w = pc.explained_variance_ratio_
    w = w / w.sum()
    return pc.transform(Xs) @ w


wd_icc = wd_table(icc)
wd_gc = wd_table(gc)
feats48 = [c for c in wd_icc.columns if c not in ('Well_ID', 'Day')]
feats40 = [c for c in feats48 if not c.startswith('CavityNum')]

d3 = wd_gc[wd_gc.Day == 'D3'].set_index('Well_ID')
d5 = wd_gc[wd_gc.Day == 'D5'].set_index('Well_ID')
dl = pd.DataFrame({c: d5[c] - d3[c] for c in feats48})
dl['ATP'] = dl.index.map(ATP_GC)
dl = dl.dropna()
fv = [c for c in feats48 if dl[c].nunique() > 1]

print('=== 变体矩阵 (同一 GC 原分割数据, n=36) ===')
res = []
for tag, fn in [
    ('A  论文复刻: ΔF 冻结ICC 40feat 无log', lambda: dF_score(wd_icc, wd_gc, feats40)),
    ('C1 ΔF 自训练GC 40feat 无log', lambda: dF_score(wd_gc, wd_gc, feats40)),
    ('C2 ΔF 冻结ICC 48feat 无log', lambda: dF_score(wd_icc, wd_gc, feats48)),
    ('C3 ΔF 自训练GC 40feat log1p', lambda: dF_score(wd_gc, wd_gc, feats40, log=True)),
    ('C4 ΔF 冻结ICC 40feat log1p', lambda: dF_score(wd_icc, wd_gc, feats40, log=True)),
    (f'C6 Delta-PCA 无log 全{len(fv)}feat', lambda: delta_pca(dl, fv)),
    ('C7 Delta-PCA log1p (B1 对照)', lambda: delta_pca(dl, fv, log=True)),
]:
    s = fn()
    if not isinstance(s, pd.Series):
        s = pd.Series(s, index=dl.index)
    df_ = s.to_frame('dF')
    df_['ATP'] = df_.index.map(ATP_GC)
    df_ = df_.dropna()
    r, p = pearsonr(df_['dF'], df_['ATP'])
    rho, _ = spearmanr(df_['dF'], df_['ATP'])
    res.append((tag, r, p, rho))
    print(f'  {tag:<40s} r={r:+.4f} (p={p:.1e})  rho={rho:+.4f}  |r|={abs(r):.4f}')
