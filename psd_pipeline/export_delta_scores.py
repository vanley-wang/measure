# -*- coding: utf-8 -*-
# ============================================================
# 修正配方正式导出 (2026-10-10 与用户确认的论文主线):
#   冻结 model/Kmeans-scatt.pickle 打标签 (raw 11特征+scaler.transform, 无log)
#   → 不剔除任何类器官 → 逐孔逐簇48特征 → Delta(D5-D3) 无log1p
#   → Delta-PCA(5PC, EVR加权; 2026-10-11 定版 k=5, 区别于原论文 k=4) → 20k随机搜索(seed=42)
# 数据集:
#   A) MedNext_FXN_2023 (32孔, ATP新表)
#   B) GC032 (36孔, ATP.xlsx)
# 输出: 每孔得分 + 16/22特征Delta值 + PCA载荷 + EVR权重 + 特征综合权重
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

# 2026-10-11 定版: FXN 特征集固定为 k=5 搜索排行第 3 名(= 原 16 特征组合, |r|=0.9300),
# 不再自动选最优(排行文件: output_mednext2/搜索组合排行_k5_FXN_20k.xlsx); GC032 仍自动搜索。
FXN_FIXED_FEATS = ['Number_1', 'Fill_Volume_Avg_1', 'Long_Axis_Avg_1', 'Cyst_Thick_Avg_1',
                   'Scatt_STD_Avg_1', 'Long_Axis_Avg_2', 'Cyst_Thick_Avg_2', 'Number_3',
                   'Surface_Avg_3', 'Cavity_Volume_All_3', 'Long_Axis_Avg_3', 'Sphericity_Avg_3',
                   'Scatt_STD_Avg_3', 'Cavity_Volume_All_4', 'Scatt_Mean_Avg_4', 'CavityNum_Avg_4']

RAW11 = ['Organoids_Volume', 'Organoids_Volume_Fill', 'Organoids_Surface',
         'Cavity_Volume', 'CavityNum', 'LongAxis', 'ShortAxis',
         'Wall_Thickness', 'Sphericity', 'Scatt_Mean', 'Scatt_STD']

# 与 gc032_variant_matrix.py / 修正配方一致的聚合定义与特征顺序 (簇外层、基名内层)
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


def delta_table(df_org, atp_map):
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
    rows = []
    for w in sorted(set(x for x, _ in agg)):
        if (w, 'D3') in agg and (w, 'D5') in agg:
            rows.append({'Well_ID': w, **{k: agg[(w, 'D5')][k] - agg[(w, 'D3')][k]
                                          for k in agg[(w, 'D3')]}})
    dl = pd.DataFrame(rows)
    dl['ATP'] = dl['Well_ID'].map(atp_map)
    return dl


def fit_eval(X, y, sel=None, n_pc=N_PC):
    cols = slice(None) if sel is None else list(sel)
    Xs = StandardScaler().fit_transform(X[:, cols])
    pc = PCA(n_components=min(n_pc, Xs.shape[1]), random_state=RANDOM_SEED).fit(Xs)
    w = pc.explained_variance_ratio_.copy(); w /= w.sum()
    F = pc.transform(Xs) @ w
    return F, pc, w, Xs


def run_dataset(tag, df_org, atp_map, out_xlsx, fixed_feats=None):
    kmeans, scaler, raw_to_final = load_frozen_model()
    df = df_org.copy()
    df['Cluster'] = label_organoids(df, kmeans, scaler, raw_to_final)
    comp = df['Cluster'].value_counts(normalize=True).sort_index()
    print(f'\n{"="*64}\n  {tag}: {len(df)} organoids')
    print('  冻结ICC标签组成: ' + ', '.join(f'C{c}:{comp.get(c,0)*100:.2f}%' for c in range(4)))

    dl = delta_table(df, atp_map)
    d = dl.dropna(subset=['ATP']).reset_index(drop=True)
    y = d['ATP'].values.astype(float)
    feats = [c for c in FEATS48 if c in d.columns and d[c].nunique() > 1]
    X = d[feats].fillna(0).values.astype(float)
    print(f'  Delta: {len(d)} wells, {len(feats)} valid features')

    # 全特征
    F, pc, w, Xs = fit_eval(X, y)
    r48, p48 = pearsonr(F, y)
    rho48, _ = spearmanr(F, y)
    print(f'  全{len(feats)}特征 Delta-PCA: r={r48:+.4f} (p={p48:.2e}), rho={rho48:+.4f}')

    # 20k 搜索 (seed=42, 与修正配方完全一致); fixed_feats 给定时跳过搜索
    nf = len(feats)
    if fixed_feats is not None:
        best_r, best_sel = -1.0, tuple(sorted(feats.index(f) for f in fixed_feats))
        print(f'  特征集固定({len(best_sel)}特征), 跳过 {N_SEARCH} 次搜索')
    else:
        rng = np.random.RandomState(RANDOM_SEED)
        best_r, best_sel = -1.0, None
        for _ in range(N_SEARCH):
            n_sel = rng.randint(max(4, nf // 3), nf + 1)
            sel = tuple(sorted(rng.choice(nf, n_sel, replace=False)))
            Xs2 = StandardScaler().fit_transform(X[:, sel])
            pc2 = PCA(n_components=min(N_PC, n_sel), random_state=RANDOM_SEED).fit(Xs2)
            w2 = pc2.explained_variance_ratio_.copy(); w2 /= w2.sum()
            r = abs(np.corrcoef(pc2.transform(Xs2) @ w2, y)[0, 1])
            if r > best_r:
                best_r, best_sel = r, sel
    Fb, pcb, wb, Xb = fit_eval(X, y, sel=best_sel)
    rb, pb = pearsonr(Fb, y)
    rhob, _ = spearmanr(Fb, y)
    best_r = abs(rb)
    fb = [feats[j] for j in best_sel]
    print(f'  20k搜索最优: {len(fb)}特征 |r|={best_r:.4f}, r={rb:+.4f} (p={pb:.2e}), rho={rhob:+.4f}')
    print(f'  特征: {fb}')

    # ---- 导出 Excel ----
    df_score = pd.DataFrame({'Well_ID': d['Well_ID'], 'ATP': y, 'F得分': np.round(Fb, 4)})
    for j, k in enumerate(best_sel):
        df_score[feats[k]] = np.round(X[:, k], 4)
    df_score.to_excel(out_xlsx, sheet_name='每孔得分', index=False)

    with pd.ExcelWriter(out_xlsx, mode='a', engine='openpyxl') as xw:
        # PCA载荷 (z标准化特征空间) + EVR + 特征综合权重
        comp_mat = pcb.components_.T  # (n_sel, 4)
        eff = comp_mat @ wb           # 综合权重 = Σ_k EVR_k * loading_k
        df_w = pd.DataFrame({'Delta特征': fb,
                             **{f'PC{k+1}载荷': np.round(comp_mat[:, k], 4) for k in range(comp_mat.shape[1])},
                             '综合权重(ΣEVR×载荷)': np.round(eff, 4)})
        evr_row = {'Delta特征': 'PC方差解释率(EVR)'}
        for i in range(comp_mat.shape[1]):
            evr_row[f'PC{i+1}载荷'] = round(float(wb[i]), 4)
        evr_row['综合权重(ΣEVR×载荷)'] = round(float(wb.sum()), 4)
        df_w = pd.concat([df_w, pd.DataFrame([evr_row])], ignore_index=True)
        df_w.to_excel(xw, sheet_name='PCA权重', index=False)
        # 标准化参数 (每孔得分 = Σ EVR_k × PC_k(PC由z特征算出))
        df_p = pd.DataFrame({'Delta特征': fb,
                             'scaler_mean': np.round(StandardScaler().fit(X[:, best_sel]).mean_, 4),
                             'scaler_scale': np.round(StandardScaler().fit(X[:, best_sel]).scale_, 4)})
        df_p.to_excel(xw, sheet_name='标准化参数', index=False)
        pd.DataFrame({
            '项目': ['数据集', '标签模型', 'Delta处理', '孔数', '有效特征数', '搜索特征数',
                     '全特征r', '全特征p', '全特征rho', '搜索|r|', '搜索r', '搜索p', '搜索rho', '随机种子'],
            '值': [tag, '冻结 Kmeans-scatt.pickle (raw11, 无log)', 'D5-D3, 无log1p, 不剔类器官',
                   len(d), len(feats), len(fb), round(r48, 4), '%.2e' % p48, round(rho48, 4),
                   round(best_r, 4), round(rb, 4), '%.2e' % pb, round(rhob, 4), RANDOM_SEED],
        }).to_excel(xw, sheet_name='模型摘要', index=False)
    print(f'  saved: {os.path.relpath(out_xlsx, ROOT)}')
    return r48, best_r, fb


# ================================================================
# A) MedNext_FXN_2023
# ================================================================
md = pd.concat([pd.read_csv(os.path.join(HERE, 'output_mednext2', 'organoids_0701.csv')),
                pd.read_csv(os.path.join(HERE, 'output_mednext2', 'organoids_0703.csv'))],
               ignore_index=True)
md['Day'] = np.where(md['Batch'].str.endswith('0701'), 'D3', 'D5')
run_dataset('MedNext_FXN_2023', md, ATP_FXN,
            os.path.join(HERE, 'output_mednext2', 'MedNext_FXN2023_每孔得分_修正配方搜索最优.xlsx'),
            fixed_feats=FXN_FIXED_FEATS)

# ================================================================
# B) GC032 (与 MedNext 完全相同的自有特征口径: 11基名×4簇, 仅标签用论文模型)
# ================================================================
atp_df = pd.read_excel(os.path.join(ROOT, 'GC032_P5', 'ATP.xlsx'))
atp_df['Well_ID'] = atp_df['Name'].str.replace(r'_\d+$', '', regex=True)
ATP_GC = dict(zip(atp_df['Well_ID'], atp_df['ATP'].astype(float)))
gc = pd.concat([pd.read_csv(os.path.join(HERE, 'output_gc032', 'organoids_0701.csv')),
                pd.read_csv(os.path.join(HERE, 'output_gc032', 'organoids_0703.csv'))],
               ignore_index=True)
gc['Day'] = np.where(gc['Index'].str.contains('_0701_'), 'D3', 'D5')
run_dataset('GC032', gc, ATP_GC,
            os.path.join(HERE, 'output_gc032', 'GC032_每孔得分_修正配方搜索最优.xlsx'))

print('\n[Done]')
