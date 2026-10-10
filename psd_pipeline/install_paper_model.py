# -*- coding: utf-8 -*-
# 一次性脚本: 将论文原版 K6 模型装入 repo 的 model/Kmeans-scatt.pickle
# 旧的重训 K4 版已备份为 model/Kmeans-scatt_K4retrain_backup.pickle
import pickle
import warnings

warnings.filterwarnings('ignore')

RAW11 = ['Organoids_Volume', 'Organoids_Volume_Fill', 'Organoids_Surface',
         'Cavity_Volume', 'CavityNum', 'LongAxis', 'ShortAxis',
         'Wall_Thickness', 'Sphericity', 'Scatt_Mean', 'Scatt_STD']

km = pickle.load(open('model/paper_original/Kmeans-scatt.pickle', 'rb'))
sc = pickle.load(open('model/paper_original/scaler-scatt.pickle', 'rb'))
assert km.n_clusters == 6, f'原版应为 K=6, 实际 K={km.n_clusters}'

pkg = {
    'kmeans': km,
    'scaler': sc,
    'raw_to_final': {3: 0, 5: 0, 1: 1, 0: 2, 4: 2, 2: 3},   # 论文 cluster-merge.py 的 numeric_map
    'feature_names': RAW11,
    'model_type': 'KMeans K6 + numeric_map (论文原版, 2026-10-10 自论文原始代码装入)',
    'label_desc': {0: '巨大囊泡型(红)', 1: '中等过渡型(黄)',
                   2: '小体积基准型(绿)', 3: '高散射实心型(蓝)'},
}
with open('model/Kmeans-scatt.pickle', 'wb') as f:
    pickle.dump(pkg, f)
print('OK: model/Kmeans-scatt.pickle = 论文原版 K6 + numeric_map')
