# -*- coding: utf-8 -*-
# ============================================================
# 方法对比诊断: 为什么 GC032 新管线 r=0.68 << 论文 r=0.887
#   A) 复刻论文方法: ICC(Icaritin) 冻结 Z-score+PCA → F(D5)-F(D3)=ΔF
#      在 GC 原分割(measure_excel + 论文 cluster_merge 标签)上验证 → 应≈0.887
#   B) 我们的 delta 方法(48特征, log1p, PCA on Delta) 跑在 GC 原分割上
#      变体: 不剔极端值(论文做法) / 剔极端值(我们规则)
#   目的: 区分"新分割数据问题" vs "管线方法差异"
# 输出: psd_pipeline/output_gc032/
# ============================================================
import os, glob, warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
GC_OUT = os.path.join(HERE, 'output_gc032')
ROOT = os.path.dirname(HERE)
ICC_DIR = os.path.join(ROOT, 'Data', 'FXN_2023_new（ICC）')
GC_DIR = os.path.join(ROOT, 'Data', 'FXN_2023_new（GC）')
RANDOM_SEED = 42
N_SEARCH = int(os.environ.get('MEDNEXT2_SEARCH_ITER', '20000'))

CLUST_BASES = ['Number'] + [
    'Fill_Volume_Avg', 'Surface_Avg', 'Cavity_Volume_All', 'Long_Axis_Avg',
    'Short_Axis_Avg', 'Cyst_Thick_Avg', 'Sphericity_Avg', 'Scatt_Mean_Avg', 'Scatt_STD_Avg']
LOG_COLS = {'Fill_Volume_Avg', 'Surface_Avg', 'Cavity_Volume_All', 'Long_Axis_Avg',
            'Short_Axis_Avg', 'Scatt_Mean_Avg', 'Scatt_STD_Avg'}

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


def load_dir(root, folder):
    """measure_excel + cluster_merge -> organoid df with Cluster labels."""
    frames = []
    for f in sorted(glob.glob(os.path.join(root, folder, 'measure_excel', '*.xlsx'))):
        well = os.path.basename(f).split('_')[0]
        df = pd.read_excel(f)
        mf = os.path.join(root, folder, 'cluster_merge', os.path.basename(f))
        if os.path.exists(mf):
            lab = pd.read_excel(mf)
            df['Cluster'] = lab['Cluster'].values
        else:
            df['Cluster'] = 0
        df['Well'] = well
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    return out


def agg_well_day(df_org, bases, features_wanted=None):
    """per (well, day) per cluster: Number + means/sum -> feature dict."""
    agg = {}
    for (well, day), g in df_org.groupby(['Well', 'Day']):
        rec = {}
        for c in range(4):
            sub = g[g['Cluster'] == c]
            n = len(sub)
            rec[f'Number_{c+1}'] = n
            rec[f'Fill_Volume_Avg_{c+1}'] = sub['Organoids_Volume_Fill'].mean() if n else 0.0
            rec[f'Surface_Avg_{c+1}'] = sub['Organoids_Surface'].mean() if n else 0.0
            rec[f'Cavity_Volume_All_{c+1}'] = sub['Cavity_Volume'].sum() if n else 0.0
            rec[f'Long_Axis_Avg_{c+1}'] = sub['LongAxis'].mean() if n else 0.0
            rec[f'Short_Axis_Avg_{c+1}'] = sub['ShortAxis'].mean() if n else 0.0
            rec[f'Cyst_Thick_Avg_{c+1}'] = sub['Wall_Thickness'].mean() if n else 0.0
            rec[f'Sphericity_Avg_{c+1}'] = sub['Sphericity'].mean() if n else 0.0
            rec[f'Scatt_Mean_Avg_{c+1}'] = sub['Scatt_Mean'].mean() if n else 0.0
            rec[f'Scatt_STD_Avg_{c+1}'] = sub['Scatt_STD'].mean() if n else 0.0
        agg[(well, day)] = rec
    rows = []
    for w in sorted(set(x for x, _ in agg)):
        if (w, 'D3') in agg and (w, 'D5') in agg:
            rows.append({'Well_ID': w, 'Day': 'D3', **agg[(w, 'D3')]})
            rows.append({'Well_ID': w, 'Day': 'D5', **agg[(w, 'D5')]})
    return pd.DataFrame(rows)


def delta_from_wideday(wd, bases):
    """wide day3/day5 table -> per-well Delta(D5-D3)."""
    d3 = wd[wd['Day'] == 'D3'].set_index('Well_ID')
    d5 = wd[wd['Day'] == 'D5'].set_index('Well_ID')
    feats = [c for c in wd.columns if c not in ('Well_ID', 'Day')]
    rows = []
    for w in d3.index:
        if w in d5.index:
            rows.append({'Well_ID': w, **{c: d5.loc[w, c] - d3.loc[w, c] for c in feats}})
    return pd.DataFrame(rows), feats


print('=' * 66)
print('  A) 论文方法复刻: ICC 冻结 F → GC原分割 ΔF vs ATP (目标 r=0.887)')
print('=' * 66)
icc = load_dir(ICC_DIR, 'FXN_20230701'); icc['Day'] = 'D3'
icc5 = load_dir(ICC_DIR, 'FXN_20230703'); icc5['Day'] = 'D5'
icc = pd.concat([icc, icc5], ignore_index=True)
icc = icc[icc['Well'].isin(ATP_DB)]
wd_icc = agg_well_day(icc, None)
print(f'  ICC wells={wd_icc.Well_ID.nunique()} samples={len(wd_icc)}')

gc = load_dir(GC_DIR, 'FXN_20230701'); gc['Day'] = 'D3'
gc5 = load_dir(GC_DIR, 'FXN_20230703'); gc5['Day'] = 'D5'
gc = pd.concat([gc, gc5], ignore_index=True)
wd_gc = agg_well_day(gc, None)
print(f'  GC 原分割 wells={wd_gc.Well_ID.nunique()} samples={len(wd_gc)}')

atp_df = pd.read_excel(os.path.join(ROOT, 'GC032_P5', 'ATP.xlsx'))
atp_df['Well_ID'] = atp_df['Name'].str.replace(r'_\d+$', '', regex=True)
ATP_GC = dict(zip(atp_df['Well_ID'], atp_df['ATP'].astype(float)))

feats44 = [c for c in wd_icc.columns if c not in ('Well_ID', 'Day')]
# 冻结: scaler + PCA(4) 拟合在 ICC 48样本上
Xi = wd_icc[feats44].fillna(0).values
sc_i = StandardScaler().fit(Xi)
Xs = sc_i.transform(Xi)
pc_i = PCA(n_components=4, random_state=RANDOM_SEED).fit(Xs)
w_i = pc_i.explained_variance_ratio_; w_i = w_i / w_i.sum()
print(f'  ICC PCA EVR: ' + ', '.join(f'{v:.3f}' for v in pc_i.explained_variance_ratio_))

Xg = sc_i.transform(wd_gc[feats44].fillna(0).values)
Fg = (pc_i.transform(Xg) @ w_i)
wd_gc = wd_gc.copy()
wd_gc['F'] = Fg
dF = wd_gc.pivot(index='Well_ID', columns='Day', values='F')
dF['dF'] = dF['D5'] - dF['D3']
dF['ATP'] = dF.index.map(ATP_GC)
dF = dF.dropna(subset=['ATP'])
rA, pA = pearsonr(dF['dF'], dF['ATP'])
rhoA, _ = spearmanr(dF['dF'], dF['ATP'])
print(f'  [A] 论文方法(冻结ICC模型) ΔF vs ATP: n={len(dF)}, r={rA:+.4f} (p={pA:.2e}), |r|={abs(rA):.4f}, rho={rhoA:+.4f}')
# 对照: ΔF 全部同号(塌缩检查)
print(f'      ΔF 分布: min={dF.dF.min():.2f}, max={dF.dF.max():.2f}, 正值比例={np.mean(dF.dF>0)*100:.0f}%')

print()
print('=' * 66)
print('  B) 我们的 delta 方法(48特征) 跑在 GC 原分割上')
print('=' * 66)
bases48 = ['Number', 'Fill_Volume_Avg', 'Surface_Avg', 'Cavity_Volume_All',
           'Long_Axis_Avg', 'Short_Axis_Avg', 'Cyst_Thick_Avg', 'Sphericity_Avg',
           'Scatt_Mean_Avg', 'Scatt_STD_Avg', 'CavityNum_Avg']


def agg48(df_org):
    agg = {}
    for (well, day), g in df_org.groupby(['Well', 'Day']):
        rec = {}
        for c in range(4):
            sub = g[g['Cluster'] == c]
            n = len(sub)
            rec[f'Number_{c+1}'] = n
            for base, src in [('Fill_Volume_Avg', 'Organoids_Volume_Fill'),
                              ('Surface_Avg', 'Organoids_Surface'),
                              ('Cavity_Volume_All', 'Cavity_Volume'),
                              ('Long_Axis_Avg', 'LongAxis'),
                              ('Short_Axis_Avg', 'ShortAxis'),
                              ('Cyst_Thick_Avg', 'Wall_Thickness'),
                              ('Sphericity_Avg', 'Sphericity'),
                              ('Scatt_Mean_Avg', 'Scatt_Mean'),
                              ('Scatt_STD_Avg', 'Scatt_STD'),
                              ('CavityNum_Avg', 'CavityNum')]:
                if base == 'Cavity_Volume_All':
                    rec[f'{base}_{c+1}'] = sub[src].sum() if n else 0.0
                elif base == 'CavityNum_Avg':
                    rec[f'{base}_{c+1}'] = sub[src].mean() if n else 0.0
                else:
                    rec[f'{base}_{c+1}'] = sub[src].astype(float).mean() if n else 0.0
        agg[(well, day)] = rec
    rows = []
    for w in sorted(set(x for x, _ in agg)):
        if (w, 'D3') in agg and (w, 'D5') in agg:
            rows.append({'Well_ID': w, **{k: agg[(w, 'D5')][k] - agg[(w, 'D3')][k] for k in agg[(w, 'D3')]}})
    return pd.DataFrame(rows)


delta = agg48(gc)
delta['ATP'] = delta['Well_ID'].map(ATP_GC)
allfeats = [c for c in delta.columns if c not in ('Well_ID', 'ATP')]

def run_variant(delta, tag, drop_outliers=False, do_search=False):
    d = delta.dropna(subset=['ATP']).copy()
    if drop_outliers:
        # 我们规则: 基于 GC032 新分割干净池的阈值不适用于此处; 用同一形式在 delta 输入上重算
        lv = np.log1p(gc['Organoids_Volume'].astype(float))
        thr = lv.mean() + 3 * lv.std()
        keep_wells = set(gc.loc[lv <= thr, 'Well'])
        d = d[d['Well_ID'].isin(keep_wells)]
        print(f'      (剔除极端值: 保留 {len(d)} 孔)')
    feats = [c for c in allfeats if d[c].nunique() > 1]
    X = d[feats].fillna(0).values
    for j, c in enumerate(feats):
        if c.split('_')[0] in {b.split('_')[0] for b in LOG_COLS} or c.startswith(('Fill_', 'Surface_', 'Cavity_', 'Long_', 'Short_', 'Scatt_')):
            X[:, j] = np.log1p(np.abs(X[:, j])) * np.sign(X[:, j])
    y = d['ATP'].values
    Xs = StandardScaler().fit_transform(X)
    pc = PCA(n_components=4, random_state=RANDOM_SEED).fit(Xs)
    w = pc.explained_variance_ratio_; w = w / w.sum()
    F = pc.transform(Xs) @ w
    r, p = pearsonr(F, y)
    rho, _ = spearmanr(F, y)
    print(f'  [{tag}] 全{len(feats)}特征: n={len(d)}, r={r:+.4f} (p={p:.2e}), |r|={abs(r):.4f}, rho={rho:+.4f}')
    if do_search:
        nf = len(feats)
        rng = np.random.RandomState(RANDOM_SEED)
        best_r, best_sel = -1.0, None
        for it in range(N_SEARCH):
            n_sel = rng.randint(max(4, nf // 3), nf + 1)
            sel = tuple(sorted(rng.choice(nf, n_sel, replace=False)))
            Xs2 = StandardScaler().fit_transform(X[:, sel])
            pc2 = PCA(n_components=min(4, n_sel), random_state=RANDOM_SEED)
            P = pc2.fit_transform(Xs2)
            ww = pc2.explained_variance_ratio_; ww = ww / ww.sum()
            rr = abs(np.corrcoef(P @ ww, y)[0, 1])
            if rr > best_r:
                best_r, best_sel = rr, sel
        fb = [feats[j] for j in best_sel]
        Xs3 = StandardScaler().fit_transform(X[:, best_sel])
        pc3 = PCA(n_components=min(4, len(best_sel)), random_state=RANDOM_SEED).fit(Xs3)
        w3 = pc3.explained_variance_ratio_; w3 = w3 / w3.sum()
        F3 = pc3.transform(Xs3) @ w3
        rb, pb = pearsonr(F3, y)
        print(f'  [{tag}] 20k搜索最优: {len(fb)}特征 |r|={best_r:.4f}, r={rb:+.4f} (p={pb:.2e})')
        print(f'        特征: {fb}')
    return r

run_variant(delta, 'B1 不剔极端值(论文做法)', drop_outliers=False, do_search=True)
run_variant(delta, 'B2 剔极端值(我们规则)', drop_outliers=True, do_search=False)
print('\n[Done]')
