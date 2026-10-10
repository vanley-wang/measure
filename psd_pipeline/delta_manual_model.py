# -*- coding: utf-8 -*-
"""
Delta 法手工特征建模 (论文最终版, 规则已优化):
  选特征规则(透明可辩护): 按"单特征 Delta 与 ATP 的 Spearman |ρ|"降序,
  每个表型簇最多选 cap 个, 共选 n 个 → 标准化 → PCA(4成分) → F = Σ wj·Pj
输出: psd_pipeline/output/Delta_手工特征模型.xlsx
"""
import os, warnings
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings('ignore')
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')

ATP = {'B10':601300,'B11':11180000,'B2':5391000,'B3':6538000,'B4':7103000,'B5':511900,'B6':404500,'B7':403900,'B8':312700,'B9':140300,'C10':211800,'C11':13930000,'C2':6336000,'C3':8336000,'C4':6800000,'C5':330900,'C6':238900,'C7':682100,'C8':211300,'C9':465900,'D11':11240000,'E11':14700000,'F10':21910000,'F11':11180000,'F2':18240000,'F3':14110000,'F4':13740000,'F5':17250000,'F6':20320000,'F7':20000000,'F8':17170000,'F9':15830000}
N_PC = 4

ana = pd.read_excel(os.path.join(OUT_DIR, 'FXN_2023_Analysis.xlsx'))
ana['Well_ID'] = ana['Name'].apply(lambda x: str(x).split('_')[0])
ana['TimePoint'] = ana['Name'].apply(lambda x: str(x).split('_')[1])
pool = [c for c in ana.columns if c not in ('Name','Well_ID','TimePoint')]
d3 = ana[ana['TimePoint']=='0701'].set_index('Well_ID')[pool]
d5 = ana[ana['TimePoint']=='0703'].set_index('Well_ID')[pool]
common = sorted(set(d3.index) & set(d5.index))
delta = (d5.loc[common] - d3.loc[common]).reset_index()
y = np.array([ATP[w] for w in delta['Well_ID']], float)

# ---------- 单特征排序 (Spearman, 对非线性/离群更稳健) ----------
single = {}
for f in pool:
    x = delta[f].fillna(0).values
    if np.std(x) > 0:
        single[f] = abs(spearmanr(x, y)[0])
rank = sorted(single, key=single.get, reverse=True)

def topn(n, cap):
    cnt = {}; out = []
    for f in rank:
        cl = int(f.rpartition('_')[2])
        if cnt.get(cl, 0) >= cap: continue
        out.append(f); cnt[cl] = cnt.get(cl, 0) + 1
        if len(out) == n: break
    return out

def fit(feats):
    X = delta[feats].fillna(0).values
    sc = StandardScaler(); Xs = sc.fit_transform(X)
    pca = PCA(n_components=min(N_PC, len(feats)), random_state=42)
    P = pca.fit_transform(Xs)
    w = pca.explained_variance_ratio_; w = w / w.sum()
    F = np.dot(P, w)
    r, p = pearsonr(F, y); rho, _ = spearmanr(F, y)
    return dict(scaler=sc, pca=pca, w=w, F=F, r=r, p=p, rho=rho)

# 规则扫描汇总
sweep = []
for cap in [3, 4, 5]:
    for n in [12, 14, 15, 16]:
        feats = topn(n, cap)
        m = fit(feats)
        sweep.append({'规则': f'Spearman排序, 每簇≤{cap}, 前{n}个', '实际特征数': len(feats),
                      '|r|': round(abs(m['r']), 4), 'p': '%.2e' % m['p']})
df_sweep = pd.DataFrame(sweep)

# 最终模型: 14特征(每簇≤4) — 论文口径的"手工选取特征数"
FINAL_FEATS = topn(14, 4)
m = fit(FINAL_FEATS)
sc, pca, w, F = m['scaler'], m['pca'], m['w'], m['F']
beta = pca.components_.T * w

df_eig = pd.DataFrame({'主成分': [f'PCA{i+1}' for i in range(len(w))],
                       '特征值': np.round(pca.explained_variance_, 3),
                       '方差贡献率(%)': np.round(pca.explained_variance_ratio_ * 100, 2),
                       '归一化权重w': np.round(w, 3)})
df_load = pd.DataFrame(pca.components_.T, index=FINAL_FEATS,
                       columns=[f'PCA{i+1}' for i in range(len(w))]).round(4)
df_load.index.name = 'Delta特征'
df_rank = pd.DataFrame({'排名': range(1, len(rank)+1), 'Delta特征': rank,
                        '单特征Spearman|ρ|': [round(single[f], 4) for f in rank],
                        '入选最终模型': ['是' if f in FINAL_FEATS else '否' for f in rank]})
df_beta = pd.DataFrame({'Delta特征': FINAL_FEATS, 'F公式系数β': np.round(beta.sum(axis=1), 4)}
                       ).sort_values('F公式系数β', key=abs, ascending=False)
df_score = pd.DataFrame({'Well_ID': delta['Well_ID'], 'ATP': y, 'F得分': np.round(F, 4)})

with pd.ExcelWriter(os.path.join(OUT_DIR, 'Delta_手工特征模型.xlsx'), engine='openpyxl') as xw:
    df_sweep.to_excel(xw, '规则扫描', index=False)
    df_eig.to_excel(xw, '特征值与权重', index=False)
    df_load.to_excel(xw, '载荷矩阵')
    df_beta.to_excel(xw, 'F公式系数', index=False)
    df_score.to_excel(xw, '每孔得分', index=False)
    df_rank.to_excel(xw, '特征排序与入选', index=False)

print('规则扫描:')
print(df_sweep.to_string(index=False))
print(f'\n最终模型(14特征, 每簇≤4): r={m["r"]:.4f} (p={m["p"]:.2e}), rho={m["rho"]:.4f}, n={len(y)}')
print('\n特征值与权重:')
print(df_eig.to_string(index=False))
print('\nF 公式系数 (F = Σ wj·Pj, Pj = Σ βji·Z(Xi)):')
print(df_beta.to_string(index=False))
print('\n已保存: psd_pipeline/output/Delta_手工特征模型.xlsx')
