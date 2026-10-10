# -*- coding: utf-8 -*-
"""生成 Delta 特征解读 Excel:
Sheet1 特征字典: 48 个特征的中文含义
Sheet2 最优组合解读: Beta / 贡献占比 / 留一(LOO)影响
Sheet3 全部组合: delta 搜索完整列表(便于自选)
"""
import os, sys
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from delta_feature_search import build_delta_table_paper, ATP_DB, N_PC

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'psd_pipeline', 'output')

# ---------- 1. 特征字典 ----------
CLUSTER_INFO = {
    1: ('巨大囊泡型', '体积大、囊腔大(Cavity_Volume 高),细胞较松散'),
    2: ('中等过渡型', '体积中等、囊腔较小,介于大囊泡与实心团之间'),
    3: ('小体积基准型', '数量多、多囊,单个体积小'),
    4: ('高散射实心型', '体积极小、几乎无腔,散射均值高(细胞致密)'),
}
METRIC_INFO = {
    'Number':            '该表型簇内的类器官个数',
    'Cavity_Volume_All': '该簇所有类器官囊腔体积之和(sum)',
    'Volume_Fill_Avg':   '该簇类器官填充体积均值(凸包内实体占比体积)',
    'Volume_Avg':        '该簇类器官总体积均值',
    'Surface_Avg':       '该簇类器官表面积均值',
    'Long_Axis_Avg':     '该簇类器官长轴均值(μm)',
    'Short_Axis_Avg':    '该簇类器官短轴均值(μm)',
    'Cyst_Thick_Avg':    '该簇类器官壁厚均值(μm)',
    'Sphericity_Avg':    '该簇类器官球形度均值(0~1,越接近1越圆)',
    'Scatt_Mean_Avg':    '该簇类器官OAC(光衰减系数)均值 → 散射强度/组织致密度',
    'Scatt_STD_Avg':     '该簇类器官OAC标准差 → 内部散射异质性',
}

delta_df, pool = build_delta_table_paper()
rows = []
for feat in pool:
    base, _, suf = feat.rpartition('_')
    cluster = int(suf)
    cname, cdesc = CLUSTER_INFO[cluster]
    rows.append({
        'Delta特征名': feat,
        '基础指标': base,
        '指标含义': METRIC_INFO.get(base, ''),
        '表型簇': f'簇{cluster}',
        '簇表型': cname,
        '簇说明': cdesc,
        'Delta含义': f'Day5−Day3 该簇「{base}」的变化量(正=增大,负=减小)',
    })
dict_df = pd.DataFrame(rows)

# ---------- 2. 最优组合 + LOO ----------
best = pd.read_excel(os.path.join(OUTPUT_DIR, 'delta_search_Paper_Delta_(K6→4_mean).xlsx')).iloc[0]
best_feats = [s.strip() for s in best['features'].split(',')]

def eval_subset(feats, df):
    X = df[feats].fillna(0).values
    y = df['ATP'].values
    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)
    pca = PCA(n_components=min(N_PC, len(feats)), random_state=42)
    scores = pca.fit_transform(X_std)
    w = pca.explained_variance_ratio_ / pca.explained_variance_ratio_.sum()
    result = np.dot(scores, w)
    r, p = pearsonr(result, y)
    # Beta: PC1 loading x weight 作为近似贡献
    beta1 = pca.components_[0] * w[0]
    return r, p, beta1, result

r_full, p_full, beta1, result = eval_subset(best_feats, delta_df)

# LOO: 去掉一个特征后重算
loo_rows = []
for f in best_feats:
    rest = [x for x in best_feats if x != f]
    r_loo, _, _, _ = eval_subset(rest, delta_df)
    loo_rows.append({
        '特征': f,
        '基础指标': f.rpartition('_')[0],
        '表型簇': f'簇{int(f.rpartition("_")[2])}',
        'PC1加权Beta': beta1[best_feats.index(f)],
        '去掉后|r|': abs(r_loo),
        '|r|下降量(Δ)': abs(r_full) - abs(r_loo),
        '重要性排名': 0,
    })
loo_df = pd.DataFrame(loo_rows).sort_values('|r|下降量(Δ)', ascending=False)
loo_df['重要性排名'] = range(1, len(loo_df) + 1)
loo_df = loo_df[['重要性排名', '特征', '基础指标', '表型簇', 'PC1加权Beta', '去掉后|r|', '|r|下降量(Δ)']]

# 补充中文含义
name_map = dict(zip(dict_df['Delta特征名'], dict_df['指标含义'] + '(' + dict_df['簇表型'] + ')'))
loo_df.insert(2, '含义', loo_df['特征'].map(name_map))

# 每孔得分表(便于自画散点)
score_df = pd.DataFrame({'Well_ID': delta_df['Well_ID'], 'ATP': delta_df['ATP'], 'Delta_Score': result})

# ---------- 3. 全部组合 ----------
all_df = pd.read_excel(os.path.join(OUTPUT_DIR, 'delta_search_Paper_Delta_(K6→4_mean).xlsx'))

out_path = os.path.join(OUTPUT_DIR, 'delta_features_解读.xlsx')
with pd.ExcelWriter(out_path, engine='openpyxl') as w:
    dict_df.to_excel(w, sheet_name='特征字典48个', index=False)
    loo_df.to_excel(w, sheet_name='最优7特征解读', index=False)
    score_df.to_excel(w, sheet_name='每孔得分', index=False)
    all_df.to_excel(w, sheet_name='全部组合列表', index=False)

print(f'已保存: {out_path}')
print(f'\n最优组合整体: r={r_full:.4f} (p={p_full:.2e}), 特征数={len(best_feats)}')
print(f'\nLOO 重要性排序(去谁掉得最多谁最重要):')
print(loo_df[['重要性排名','特征','|r|下降量(Δ)']].to_string(index=False))
