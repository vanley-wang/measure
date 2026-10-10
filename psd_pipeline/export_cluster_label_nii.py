# -*- coding: utf-8 -*-
# ============================================================
# 生成 Slicer 可加载的"聚类颜色 label 影像"
#   体素值: 1=红巨大囊泡  2=黄中等过渡  3=绿小体积基准  4=蓝高散射实心  0=背景
#   与 seg 掩膜同尺寸同 affine, 在 Slicer 中与原图叠加显示
#   输出: GC032_P5/cluster_label_nii/<Well>_<0701|0703>_clusterlabel.nii.gz
# 用法: python psd_pipeline/export_cluster_label_nii.py D5 E4
# ============================================================
import os, sys, glob, pickle, warnings
import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW11 = ['Organoids_Volume', 'Organoids_Volume_Fill', 'Organoids_Surface',
         'Cavity_Volume', 'CavityNum', 'LongAxis', 'ShortAxis',
         'Wall_Thickness', 'Sphericity', 'Scatt_Mean', 'Scatt_STD']
DAYS = [('20241101', '0701'), ('20241105', '0703')]


def load_pkg():
    with open(os.path.join(ROOT, 'model', 'Kmeans-scatt.pickle'), 'rb') as f:
        return pickle.load(f)


def labels_for(df, pkg):
    X = df[RAW11].fillna(0).astype(float).values
    raw = pkg['kmeans'].predict(pkg['scaler'].transform(X))
    return np.array([pkg['raw_to_final'][int(r)] for r in raw])  # 0红 1黄 2绿 3蓝


def main(wells):
    pkg = load_pkg()
    out_dir = os.path.join(ROOT, 'GC032_P5', 'cluster_label_nii')
    os.makedirs(out_dir, exist_ok=True)
    for folder, day in DAYS:
        seg_dir = os.path.join(ROOT, 'GC032_P5', folder, 'seg')
        for well in wells:
            seg_path = os.path.join(seg_dir, f'{well}.nii.gz')
            if not os.path.exists(seg_path):
                print(f'[跳过] {seg_path} 不存在')
                continue
            csv = os.path.join(HERE, 'output_gc032', f'organoids_{day}.csv')
            df = pd.read_csv(csv)
            dfw = df[df.Well == well]
            lab_map = dict(zip(dfw.FillID.astype(int), labels_for(dfw, pkg)))

            img = nib.load(seg_path)
            seg = np.asarray(img.get_fdata(), dtype=np.uint8)
            # FillID 必须与测量管线一致: 转置 (1,0,2)->(512,800,800) 后 label
            seg_t = np.transpose(seg, (1, 0, 2))
            labeled, num = ndimage.label(seg_t > 0)
            del seg, seg_t
            lut = np.zeros(num + 1, dtype=np.uint8)
            for fid, c in lab_map.items():
                if fid <= num:
                    lut[fid] = c + 1  # 0红->1 ... 3蓝->4
            out_t = lut[labeled].astype(np.uint8)
            del labeled
            out = np.transpose(out_t, (1, 0, 2))  # 转回 (800,512,800) 原始方向以匹配 affine
            del out_t
            fp = os.path.join(out_dir, f'{well}_{day}_clusterlabel.nii.gz')
            nib.save(nib.Nifti1Image(out, img.affine), fp)
            vals, cnts = np.unique(out[out > 0], return_counts=True)
            tot = cnts.sum()
            desc = ', '.join(f'{"红黄绿蓝"[v-1]}:{100*c/tot:.1f}%' for v, c in zip(vals, cnts))
            print(f'[OK] {well} {day} -> {fp}  体素构成: {desc}')


if __name__ == '__main__':
    wells = sys.argv[1:] or ['D5', 'E4']
    main(wells)
