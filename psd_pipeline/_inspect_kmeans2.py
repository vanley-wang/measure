# -*- coding: utf-8 -*-
# 一次性诊断 (2): 拟合样本量、得分方向的 ATP 无关锚点、RGS 对照均值
import os, pickle, warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW11 = ['Organoids_Volume', 'Organoids_Volume_Fill', 'Organoids_Surface',
         'Cavity_Volume', 'CavityNum', 'LongAxis', 'ShortAxis',
         'Wall_Thickness', 'Sphericity', 'Scatt_Mean', 'Scatt_STD']
pkg = pickle.load(open(os.path.join(ROOT, 'model', 'Kmeans-scatt.pickle'), 'rb'))
km, sc = pkg['kmeans'], pkg['scaler']
print('scaler.n_samples_seen_ =', int(sc.n_samples_seen_), '| kmeans.inertia_ = %.1f | n_iter = %d' % (km.inertia_, km.n_iter_))
print('scaler mean:', dict(zip(RAW11, np.round(sc.mean_, 4))))
print('scaler scale:', dict(zip(RAW11, np.round(sc.scale_, 4))))

FXN_CTRL = ['E11', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10', 'F11', 'B11', 'C11', 'D11']
GC_CTRL = ['F7', 'F8', 'F9', 'F10', 'F11', 'F12']

def organs(tag):
    if tag == 'FXN':
        d = pd.concat([pd.read_csv(os.path.join(HERE, 'output_mednext2', 'organoids_0701.csv')),
                       pd.read_csv(os.path.join(HERE, 'output_mednext2', 'organoids_0703.csv'))], ignore_index=True)
        d['Day'] = np.where(d['Batch'].str.endswith('0701'), 'D3', 'D5')
    else:
        d = pd.concat([pd.read_csv(os.path.join(HERE, 'output_gc032', 'organoids_0701.csv')),
                       pd.read_csv(os.path.join(HERE, 'output_gc032', 'organoids_0703.csv'))], ignore_index=True)
        d['Day'] = np.where(d['Index'].str.contains('_0701_'), 'D3', 'D5')
    d['Well'] = d['Well'].astype(str).str.upper()
    d['fin'] = [pkg['raw_to_final'][r] for r in km.predict(sc.transform(d[RAW11].fillna(0).astype(float).values))]
    return d

def wells_with(c, d):
    """每个 (孔,天) 是否含表型 c"""
    d = d.copy()
    X = d[RAW11].fillna(0).astype(float).values
    d['fin'] = [pkg['raw_to_final'][r] for r in km.predict(sc.transform(X))]
    has = d.assign(h=1).pivot_table(index=['Well', 'Day'], columns='fin', values='h', aggfunc='count').fillna(0) > 0
    return has

for tag, path, ctrl in [('FXN', 'output_mednext2/MedNext_FXN2023_每孔得分_修正配方搜索最优.xlsx', FXN_CTRL),
                        ('GC', 'output_gc032/GC032_每孔得分_修正配方搜索最优.xlsx', GC_CTRL)]:
    s = pd.read_excel(os.path.join(HERE, path), sheet_name='每孔得分')
    s['Well_ID'] = s['Well_ID'].astype(str).str.upper()
    F, y = s['F得分'].values, s['ATP'].values.astype(float)
    r, p = pearsonr(F, y)
    print('\n===== %s =====' % tag)
    print('r(F,ATP)=%+.4f  sign=%+d  (r with -F = %+.4f)' % (r, int(np.sign(r)), -r))
    # ATP 无关锚点: 与"类器官总数增量 / 填充体积总量增量 / 表型2数量增量"的相关
    d = organs(tag)
    tot = d.groupby(['Well', 'Day']).agg(N=('fin', 'size'), FillV=('Organoids_Volume_Fill', 'sum')).unstack('Day')
    n2 = d[d['fin'] == 2].groupby(['Well', 'Day']).size().unstack('Day').fillna(0)
    n3 = d[d['fin'] == 3].groupby(['Well', 'Day']).size().unstack('Day').fillna(0)
    n0 = d[d['fin'] == 0].groupby(['Well', 'Day']).size().unstack('Day').fillna(0)
    n1 = d[d['fin'] == 1].groupby(['Well', 'Day']).size().unstack('Day').fillna(0)
    idx = pd.Index(s['Well_ID'])
    dN = (tot[('N', 'D5')] - tot[('N', 'D3')]).reindex(idx).values
    dV = (tot[('FillV', 'D5')] - tot[('FillV', 'D3')]).reindex(idx).values
    for name, v in [('Δ类器官总数', dN), ('Δ填充体积总量', dV),
                    ('Δ表型2(小实心)数量', (n2['D5'] - n2['D3']).reindex(idx).values),
                    ('Δ表型3(高OAC)数量', (n3['D5'] - n3['D3']).reindex(idx).values),
                    ('Δ表型0(囊状)数量', (n0['D5'] - n0['D3']).reindex(idx).values),
                    ('Δ表型1(大实心)数量', (n1['D5'] - n1['D3']).reindex(idx).values)]:
        if v is None:
            continue
        v = np.nan_to_num(np.asarray(v, dtype=float))
        rr, pp = pearsonr(F, v)
        ra, pa = pearsonr(y, v)
        print('  corr(F, %-18s) = %+.3f (p=%.1e) | corr(ATP, 同量) = %+.3f' % (name, rr, pp, ra))
    # RGS
    Score = F * np.sign(r)
    cm = Score[s['Well_ID'].isin(ctrl)].mean()
    RGS = Score / cm
    print('  对照组: n=%d, 对照均值(Score)=%.4f, F 均值=%.4f (全队列 F 均值=%.4f, sd=%.4f)' % (
        s['Well_ID'].isin(ctrl).sum(), cm, F[s['Well_ID'].isin(ctrl)].mean(), F.mean(), F.std(ddof=1)))
    print('  RGS 对照 mean=%.3f sd=%.3f | 全体 min=%.2f max=%.2f' % (
        RGS[s['Well_ID'].isin(ctrl)].mean(), RGS[s['Well_ID'].isin(ctrl)].std(ddof=1), RGS.min(), RGS.max()))
    has = wells_with(0, d)
    for c in range(4):
        miss = ~has[c]
        print('  表型%d 缺失: %d/%d 孔-天; 其中 D3缺=%d D5缺=%d 两 天都缺=%d' % (
            c, miss.sum(), len(miss), miss.xs('D3', level='Day').sum(), miss.xs('D5', level='Day').sum(),
            (miss.xs('D3', level='Day') & miss.xs('D5', level='Day')).sum()))
