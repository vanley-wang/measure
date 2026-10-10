# -*- coding: utf-8 -*-
# ============================================================
# GC032-STUNet cluster_png 渲染
#   标签 = 冻结 ICC K6+numeric_map(与数字管线一致), 读 output_gc032_stunet CSV
#   掩码 = GC032-STUNet/{20241101,20241105}/seg/<Well>.nii.gz
#   输出 = GC032-STUNet/cluster_png/<Well>_<Day>.png
# 渲染函数复用 cluster_png_render.py(相机/光照/配色完全一致)
# ============================================================
import os, sys, pickle, warnings
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from cluster_png_render import render_dataset, RAW11  # noqa: E402


def gc_stunet_labels():
    """GC032-STUNet 冻结K6标签, key=(Well,FillID,batch) — 键必须含批次防止两天FillID撞号覆盖"""
    with open(os.path.join(ROOT, 'model', 'Kmeans-scatt.pickle'), 'rb') as f:
        pkg = pickle.load(f)
    out = {}
    for b in ['0701', '0703']:
        df = pd.read_csv(os.path.join(HERE, 'output_gc032_stunet', f'organoids_{b}.csv'))
        X = df[RAW11].fillna(0).astype(float).values
        raw = pkg['kmeans'].predict(pkg['scaler'].transform(X))
        lab = [pkg['raw_to_final'][r] for r in raw]
        for (w, fid), c in zip(zip(df['Well'], df['FillID']), lab):
            out[(str(w), int(fid), b)] = int(c)
    return out


if __name__ == '__main__':
    print('=== GC032-STUNet (冻结ICC K6标签) ===')
    labels = gc_stunet_labels()
    for day, (seg_dir, batch) in {'Day3': ('GC032-STUNet/20241101/seg', '0701'),
                                  'Day5': ('GC032-STUNet/20241105/seg', '0703')}.items():
        render_dataset('GC032-STUNet', seg_dir, '', labels,
                       lambda w, f, b=batch: (w, f, b),
                       os.path.join(ROOT, 'GC032-STUNet'))
    print('[Done]')
