# -*- coding: utf-8 -*-
# 一次性诊断: 冻结 Kmeans-scatt.pickle 的中心/归并映射, 并在定版数据上验证表型顺序
import os, pickle, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW11 = ['Organoids_Volume', 'Organoids_Volume_Fill', 'Organoids_Surface',
         'Cavity_Volume', 'CavityNum', 'LongAxis', 'ShortAxis',
         'Wall_Thickness', 'Sphericity', 'Scatt_Mean', 'Scatt_STD']

pkg = pickle.load(open(os.path.join(ROOT, 'model', 'Kmeans-scatt.pickle'), 'rb'))
km, sc, r2f = pkg['kmeans'], pkg['scaler'], pkg['raw_to_final']
print('keys:', list(pkg.keys()))
print('model_type:', pkg.get('model_type'))
print('k=%d  n_features_in=%d  n_iter=%d  init=%s  %s' % (
    km.n_clusters, km.n_features_in_, km.n_iter_, km.init, km.get_params().get('algorithm')))
print('raw_to_final:', r2f)

C = km.cluster_centers_ * sc.scale_ + sc.mean_   # 还原到原始量纲
cen = pd.DataFrame(C, columns=RAW11)
cen.index.name = 'raw_k6'
print('\n--- 6 个原始簇中心 (原始量纲) ---')
print(cen.round(4).to_string())
print('\n--- 标准化空间簇中心 (z) ---')
print(pd.DataFrame(km.cluster_centers_, columns=RAW11).round(3).to_string())

# 在定版两个队列上验证归并顺序
def load(tag):
    if tag == 'FXN':
        d = pd.concat([pd.read_csv(os.path.join(HERE, 'output_mednext2', 'organoids_0701.csv')),
                       pd.read_csv(os.path.join(HERE, 'output_mednext2', 'organoids_0703.csv'))], ignore_index=True)
    else:
        d = pd.concat([pd.read_csv(os.path.join(HERE, 'output_gc032', 'organoids_0701.csv')),
                       pd.read_csv(os.path.join(HERE, 'output_gc032', 'organoids_0703.csv'))], ignore_index=True)
    X = d[RAW11].fillna(0).astype(float).values
    d['raw'] = km.predict(sc.transform(X))
    d['fin'] = [r2f[r] for r in d['raw']]
    return d

for tag in ['FXN', 'GC']:
    d = load(tag)
    print('\n===== %s: n=%d organoids =====' % (tag, len(d)))
    g = d.groupby('raw')[['Organoids_Volume_Fill', 'Cavity_Volume', 'CavityNum', 'LongAxis',
                          'Scatt_Mean', 'Sphericity', 'Wall_Thickness']].mean()
    g['n'] = d.groupby('raw').size()
    g['pct'] = g['n'] / len(d) * 100
    g['final'] = [r2f[i] for i in g.index]
    print(g.round(4).to_string())
    print('-- merged 4 phenotypes --')
    g4 = d.groupby('fin')[['Organoids_Volume_Fill', 'Cavity_Volume', 'CavityNum', 'LongAxis',
                           'Scatt_Mean', 'Sphericity']].mean()
    g4['n'] = d.groupby('fin').size()
    g4['pct'] = g4['n'] / len(d) * 100
    print(g4.round(4).to_string())
    # 空表型统计
    d['Day'] = np.where(d['Batch'].str.endswith('0701'), 'D3', 'D5') if tag == 'FXN' else \
        np.where(d['Index'].str.contains('_0701_'), 'D3', 'D5')
    wk = d.groupby(['Well', 'Day'])['fin'].agg(lambda s: set(s))
    for c in range(4):
        print('  phenotype %d 缺失的(孔,天): %d / %d' % (c, sum(c not in s for s in wk), len(wk)))
    if 'Well' in d.columns:
        nwell = d['Well'].nunique()
        print('  wells=%d  organoids/well-day mean=%.1f  min=%d' % (
            nwell, d.groupby(['Well', 'Day']).size().mean(), d.groupby(['Well', 'Day']).size().min()))
    # 44 维中哪些是常数(被 nunique()>1 剔除)
    BASES = [('Number', None), ('Fill_Volume_Avg', 'Organoids_Volume_Fill'),
             ('Surface_Avg', 'Organoids_Surface'), ('Cavity_Volume_All', 'Cavity_Volume'),
             ('Long_Axis_Avg', 'LongAxis'), ('Short_Axis_Avg', 'ShortAxis'),
             ('Cyst_Thick_Avg', 'Wall_Thickness'), ('Sphericity_Avg', 'Sphericity'),
             ('Scatt_Mean_Avg', 'Scatt_Mean'), ('Scatt_STD_Avg', 'Scatt_STD'),
             ('CavityNum_Avg', 'CavityNum')]
    agg = {}
    for (well, day), gg in d.groupby(['Well', 'Day']):
        rec = {}
        for c in range(4):
            sub = gg[gg['fin'] == c]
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
    wells = sorted(set(w for w, _ in agg))
    dl = pd.DataFrame([{'Well': w, **{k: agg[(w, 'D5')][k] - agg[(w, 'D3')][k] for k in agg[(w, 'D3')]}}
                       for w in wells if (w, 'D3') in agg and (w, 'D5') in agg])
    const = [c for c in dl.columns if c != 'Well' and dl[c].nunique() <= 1]
    print('  Delta 特征总数=%d, 常数被剔除=%s' % (dl.shape[1] - 1, const))

# 定版得分与 ATP 的方向
from scipy.stats import pearsonr
for tag, p in [('FXN', 'output_mednext2/MedNext_FXN2023_每孔得分_修正配方搜索最优.xlsx'),
               ('GC', 'output_gc032/GC032_每孔得分_修正配方搜索最优.xlsx')]:
    fp = os.path.join(HERE, p)
    if os.path.exists(fp):
        s = pd.read_excel(fp, sheet_name='每孔得分')
        r, pv = pearsonr(s['F得分'], s['ATP'])
        w = pd.read_excel(fp, sheet_name='PCA权重')
        print('\n%s: n=%d  r(F得分, ATP)=%+.4f  p=%.2e' % (tag, len(s), r, pv))
        print(w.to_string(index=False))
