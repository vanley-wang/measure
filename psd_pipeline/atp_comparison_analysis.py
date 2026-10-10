# -*- coding: utf-8 -*-
"""
ATP 新旧表对照分析:
任务1: 去掉F2后, 新/旧ATP下 Delta 法 r (nnUNet数据)
任务2: 论文原始数据(ICC)下, 新/旧ATP对应的 r (Delta法 + 论文法)
任务3: 论文原法在旧ATP下重算, 输出完整对照表 + 论文表4-4格式得分表
"""
import os, sys, glob, warnings
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.stats import pearsonr, spearmanr
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PROJECT = os.path.dirname(HERE)

from paper_step2_aggregate import compute_well_stats, NUMERIC_MAP, FEATURES, N_MERGED

# ---------------- ATP 表 ----------------
ATP_NEW = {'B10':601300,'B11':11180000,'B2':5391000,'B3':6538000,'B4':7103000,'B5':511900,'B6':404500,'B7':403900,'B8':312700,'B9':140300,'C10':211800,'C11':13930000,'C2':6336000,'C3':8336000,'C4':6800000,'C5':330900,'C6':238900,'C7':682100,'C8':211300,'C9':465900,'D11':11240000,'E11':14700000,'F10':21910000,'F11':11180000,'F2':18240000,'F3':14110000,'F4':13740000,'F5':17250000,'F6':20320000,'F7':20000000,'F8':17170000,'F9':15830000}
ATP_OLD = dict(ATP_NEW); ATP_OLD.update({'B5':1264000,'B6':2548000,'B7':1579000,'B8':3637000,'C2':4460000,'E11':12840000,'F11':14700000,'F2':26980000})

OUT_DIR = os.path.join(HERE, 'output')
DELTA_BEST6 = ['Number_3','Cavity_Volume_All_1','Volume_Fill_Avg_4','Long_Axis_Avg_3','Sphericity_Avg_2','CavityNum_Avg_4']
GROUPS = {'E11':'Control','F2':'Control','F6':'Control','F8':'Control','F9':'Control','F11':'Control',
          'B2':'20','B3':'20','B4':'20','C2':'20','C3':'20','C4':'20',
          'B5':'40','B6':'40','B7':'40','C5':'40','C6':'40','C7':'40',
          'B8':'80','B9':'80','B10':'80','C8':'80','C9':'80','C10':'80'}

# ---------------- 数据构建 ----------------
def load_measure_dir(day_dir):
    dfs = []
    for f in sorted(glob.glob(os.path.join(day_dir, '*.xlsx'))):
        df = pd.read_excel(f)
        df['Name'] = os.path.basename(f).replace('.xlsx','')
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

def build_paper_data_analysis():
    """论文原始数据(ICC): 复刻 step1 联合聚类 + step2 聚合, 不写任何模型文件"""
    legacy = os.path.join(PROJECT, 'Data', 'FXN_2023_new（ICC）')
    d3 = load_measure_dir(os.path.join(legacy, 'FXN_20230701', 'measure_excel'))
    d5 = load_measure_dir(os.path.join(legacy, 'FXN_20230703', 'measure_excel'))
    df_all = pd.concat([d3, d5], ignore_index=True)
    X = df_all[FEATURES].fillna(0).values
    X_std = StandardScaler().fit_transform(X)
    kmeans = KMeans(n_clusters=6, init='k-means++', n_init='auto', random_state=42)
    labels_k6 = kmeans.fit_predict(X_std)
    df_all['Cluster'] = [NUMERIC_MAP[l] for l in labels_k6]

    rows = []
    for name, sub in df_all.groupby('Name'):
        stats = compute_well_stats(sub)
        stats['Name'] = name
        rows.append(stats)
    df_a = pd.DataFrame(rows)
    def sk(n): p = n.split('_'); return (p[0], p[-1])
    return df_a.sort_values('Name', key=lambda s: s.map(sk)).reset_index(drop=True)

def build_delta(df_analysis):
    fa = df_analysis.copy()
    fa['Well_ID'] = fa['Name'].apply(lambda x: str(x).split('_')[0])
    fa['TimePoint'] = fa['Name'].apply(lambda x: str(x).split('_')[1])
    feats = [c for c in fa.columns if c not in ('Name','Well_ID','TimePoint')]
    d3 = fa[fa['TimePoint']=='0701'].set_index('Well_ID')[feats]
    d5 = fa[fa['TimePoint']=='0703'].set_index('Well_ID')[feats]
    common = sorted(set(d3.index) & set(d5.index))
    delta = (d5.loc[common] - d3.loc[common]).reset_index()
    return delta

# ---------------- 评分 ----------------
N_PC = 4
def delta_score(delta, feats):
    X = delta[feats].fillna(0).values
    sc = StandardScaler(); Xs = sc.fit_transform(X)
    pca = PCA(n_components=min(N_PC,len(feats)), random_state=42)
    S = pca.fit_transform(Xs)
    w = pca.explained_variance_ratio_; w = w/w.sum()
    return np.dot(S, w)

def paper_score_diff(df_analysis, feats):
    """论文原法: Day3+Day5 拼接 PCA → 每孔 End-Start"""
    fa = df_analysis.copy()
    fa['Well_ID'] = fa['Name'].apply(lambda x: str(x).split('_')[0])
    fa['TimePoint'] = fa['Name'].apply(lambda x: str(x).split('_')[1])
    X = fa[feats].fillna(0).values
    sc = StandardScaler(); Xs = sc.fit_transform(X)
    pca = PCA(n_components=N_PC, random_state=42)
    S = pca.fit_transform(Xs)
    w = pca.explained_variance_ratio_; w = w/w.sum()
    fa['Score'] = np.dot(S, w)
    d3 = fa[fa['TimePoint']=='0701'][['Well_ID','Score']].set_index('Well_ID')
    d5 = fa[fa['TimePoint']=='0703'][['Well_ID','Score']].set_index('Well_ID')
    m = d5.join(d3, lsuffix='_End', rsuffix='_Start', how='inner')
    m['Diff'] = m['Score_End'] - m['Score_Start']
    return m.reset_index()

def r_of(score_series, wells, atp, drop_f2=False):
    y = np.array([atp.get(w, np.nan) for w in wells], float)
    x = np.asarray(score_series, float)
    ok = ~np.isnan(y)
    if drop_f2:
        ok = ok & (np.array(wells) != 'F2')
    return pearsonr(x[ok], y[ok])[0], spearmanr(x[ok], y[ok])[0], int(ok.sum())

# ---------------- 论文法子集重评估(旧ATP) ----------------
def reeval_paper_search(df_analysis, top_n=300):
    fs = pd.read_excel(os.path.join(OUT_DIR, 'feature_search_results.xlsx')).head(top_n)
    best = (0, None, None)
    for _, row in fs.iterrows():
        feats = [s.strip() for s in row['features'].split(',')]
        m = paper_score_diff(df_analysis, feats)
        for atp_name, atp in [('新', ATP_NEW), ('旧', ATP_OLD)]:
            r, rho, n = r_of(m['Diff'], m['Well_ID'], atp)
            if atp_name=='旧' and abs(r) > abs(best[0]):
                best = (r, feats, rho)
    return best

# ---------------- Delta 搜索 ----------------
def delta_search(delta, pool, atp, n_iter=8000):
    y = np.array([atp[x] for x in delta['Well_ID']], float)
    Xf = delta[pool].fillna(0).values
    def trial(seed):
        rng = np.random.RandomState(seed)
        k = rng.randint(3, min(len(pool)+1, 25))
        idx = np.sort(rng.choice(len(pool), k, replace=False))
        try:
            sc = StandardScaler(); Xs = sc.fit_transform(Xf[:, idx])
            pca = PCA(n_components=min(N_PC,k), random_state=42)
            S = pca.fit_transform(Xs)
            w = pca.explained_variance_ratio_; w = w/w.sum()
            res = np.dot(S, w)
            if np.std(res)==0: return None
            r,_ = pearsonr(res, y)
            return abs(r), [pool[i] for i in idx]
        except Exception:
            return None
    out = Parallel(n_jobs=-1)(delayed(trial)(s) for s in np.random.randint(0, 10**8, n_iter))
    out = [o for o in out if o]
    out.sort(key=lambda t: -t[0])
    return out[0]

# ================= 主流程 =================
print('加载数据...')
ana_nn = pd.read_excel(os.path.join(OUT_DIR, 'FXN_2023_Analysis.xlsx'))          # nnUNet 数据
ana_paper = build_paper_data_analysis()                                          # 论文 ICC 数据
ana_paper.to_excel(os.path.join(OUT_DIR, 'FXN_2023_Analysis_PaperICC.xlsx'), index=False)
print(f'  nnUNet wells: {ana_nn["Name"].nunique()}, 论文ICC wells: {ana_paper["Name"].nunique()}')

delta_nn = build_delta(ana_nn)
delta_paper = build_delta(ana_paper)

# 论文法最优14特征
fs_row0 = pd.read_excel(os.path.join(OUT_DIR, 'feature_search_results.xlsx')).iloc[0]
PAPER_BEST14 = [s.strip() for s in fs_row0['features'].split(',')]

rows = []
def add(method, data, atp_name, full_best, r, rho, n):
    rows.append({'方法':method,'数据':data,'ATP表':atp_name,'特征集':full_best,
                 'r':round(r,4),'Spearman_rho':round(rho,4),'n孔':n})

# --- 任务1: 去F2 ---
print('\n=== 任务1: 去掉F2异常值 (nnUNet数据) ===')
res_d6 = delta_score(delta_nn, DELTA_BEST6)
for atp_name, atp in [('新表', ATP_NEW), ('旧表', ATP_OLD)]:
    r, rho, n = r_of(res_d6, delta_nn['Well_ID'], atp)
    add('Delta法(6特征)','nnUNet',atp_name,'最优6特征·含F2',r,rho,n)
    r2, rho2, n2 = r_of(res_d6, delta_nn['Well_ID'], atp, drop_f2=True)
    add('Delta法(6特征)','nnUNet',atp_name,'最优6特征·去F2',r2,rho2,n2)
    print(f'  {atp_name}: 含F2 r={r:.4f} (n={n}) | 去F2 r={r2:.4f} (n={n2})')

# --- 任务2: 论文ICC数据 ---
print('\n=== 任务2: 论文原始数据(ICC), 新旧ATP ===')
for atp_name, atp in [('新表', ATP_NEW), ('旧表', ATP_OLD)]:
    # Delta 全特征 & 最优6
    pool = [c for c in delta_paper.columns if c not in ('Well_ID','ATP','ATP_Log') if c in delta_paper.columns]
    r, rho, n = r_of(delta_score(delta_paper, pool), delta_paper['Well_ID'], atp)
    add('Delta法','论文ICC',atp_name,f'全{len(pool)}特征',r,rho,n)
    r, rho, n = r_of(delta_score(delta_paper, DELTA_BEST6), delta_paper['Well_ID'], atp)
    add('Delta法','论文ICC',atp_name,'最优6特征',r,rho,n)
    # 论文法 全特征 & 最优14
    pool_p = [c for c in ana_paper.columns if c not in ('Name',)]
    m = paper_score_diff(ana_paper, pool_p)
    r, rho, n = r_of(m['Diff'], m['Well_ID'], atp)
    add('论文原法','论文ICC',atp_name,f'全{len(pool_p)}特征',r,rho,n)
    m = paper_score_diff(ana_paper, PAPER_BEST14)
    r, rho, n = r_of(m['Diff'], m['Well_ID'], atp)
    add('论文原法','论文ICC',atp_name,'最优14特征',r,rho,n)

# Delta 搜索 (论文数据, 两表各一次)
for atp_name, atp in [('新表', ATP_NEW), ('旧表', ATP_OLD)]:
    pool = [c for c in delta_paper.columns if c not in ('Well_ID',)]
    br, bfeats = delta_search(delta_paper, pool, atp, n_iter=8000)
    add('Delta法','论文ICC',atp_name,f'搜索最优({len(bfeats)}特征)',br,br,None)
    print(f'  Delta搜索 论文ICC {atp_name}: best|r|={br:.4f}  {bfeats}')

# --- 任务3: 论文法在旧ATP ---
print('\n=== 任务3: 论文原法 旧ATP (nnUNet数据) ===')
m14 = paper_score_diff(ana_nn, PAPER_BEST14)
for atp_name, atp in [('新表', ATP_NEW), ('旧表', ATP_OLD)]:
    r, rho, n = r_of(m14['Diff'], m14['Well_ID'], atp)
    add('论文原法(14特征)','nnUNet',atp_name,'最优14特征',r,rho,n)
    r2, rho2, n2 = r_of(m14['Diff'], m14['Well_ID'], atp, drop_f2=True)
    add('论文原法(14特征)','nnUNet',atp_name,'最优14特征·去F2',r2,rho2,n2)
    print(f'  {atp_name}: 含F2 r={r:.4f} | 去F2 r={r2:.4f} (n={n2})')

br_old, feats_old, _ = reeval_paper_search(ana_nn, top_n=300)
add('论文原法','nnUNet','旧表',f'重搜索最优({len(feats_old)}特征)',br_old,br_old,None)
print(f'  论文法 旧ATP 重搜索(top300重评): best|r|={br_old:.4f}')
add('论文原法(文献值)','—','—','Score_Diff',0.9584,0.9584,None)

df_cmp = pd.DataFrame(rows)

# --- 论文表4-4格式得分表 (论文ICC数据, 论文法最优14特征, 新ATP) ---
fa = ana_paper.copy()
fa['Well_ID'] = fa['Name'].apply(lambda x: str(x).split('_')[0])
fa['TimePoint'] = fa['Name'].apply(lambda x: str(x).split('_')[1])
m14p = paper_score_diff(ana_paper, PAPER_BEST14).set_index('Well_ID')
tbl = []
for w in sorted(GROUPS, key=lambda x: list(GROUPS).index(x)):
    if w not in m14p.index: continue
    tbl.append({'No.': len(tbl)+1, 'Drug Concentration (umol/L)': GROUPS[w], 'Wells': w,
                'Growth Score Day3': round(m14p.loc[w,'Score_Start'],3),
                'Growth Score Day5': round(m14p.loc[w,'Score_End'],3),
                'Relative Growth Score (Day5-Day3)': round(m14p.loc[w,'Diff'],3),
                'ATP (RLU)': ATP_NEW[w]})
df_tbl = pd.DataFrame(tbl)

with pd.ExcelWriter(os.path.join(OUT_DIR, 'ATP对照分析.xlsx'), engine='openpyxl') as w:
    df_cmp.to_excel(w, sheet_name='汇总对照表', index=False)
    df_tbl.to_excel(w, sheet_name='论文表4-4格式得分(论文ICC)', index=False)
    delta_nn[['Well_ID']].assign(Delta_Score=res_d6).to_excel(w, sheet_name='nnUNet_Delta得分', index=False)

print('\n=== 汇总对照表 ===')
print(df_cmp.to_string(index=False))
print('\n已保存: psd_pipeline/output/ATP对照分析.xlsx')
