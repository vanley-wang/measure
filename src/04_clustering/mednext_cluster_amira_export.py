# -*- coding: utf-8 -*-
# 把 MedNext_FXN_2023 的分割 nii + 冻结ICC聚类标签 生成 Amira 工程
#   输出: MedNext_FXN_2023/cluster_amira/{well}.hx
#         MedNext_FXN_2023/cluster_amira/{well}-files/{well}_{tag}_Unified_Labels.tif.am
# 数据链:
#   掩码  MedNext_FXN_2023/FXN_{0701,0703}_seg/{Well}_1.nii.gz (二值)
#         transpose(1,0,2) -> (512,800,800), ndimage.label 得 FillID
#         (与 cluster_png_render.py 同轴序/同连通性, 保证和已有 PNG 同源)
#   标签  psd_pipeline/output_mednext2/organoids_{tag}.csv 的 RAW11 特征
#         -> model/Kmeans-scatt.pickle (冻结ICC模型) -> raw_to_final 0-3
#   颜色  final 0-3 -> 体素值 1-4 = 红黄绿蓝 (与 ICC cluster_amira 同约定,
#         colormap 文件直接复制其 B9-files)
# 未进 CSV 的连通域保持 0(不上色), 与 cluster_png_render 的跳过逻辑一致
import os
import pickle
import shutil
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(ROOT, 'MedNext_FXN_2023')
OUT_DIR = os.path.join(BASE, 'cluster_amira')
PSD = os.path.join(ROOT, 'psd_pipeline', 'output_mednext2')
TAGS = ['0701', '0703']
HDR_MARKER = b'# Data section follows\n@1\n'
COLORMAPS = ['My_colormap.am', 'labels.am', 'physics.icol.am']
ICC_CA = os.path.join(ROOT, 'Data', 'FXN_2023_new（ICC）', 'cluster_amira')
RAW11 = ['Organoids_Volume', 'Organoids_Volume_Fill', 'Organoids_Surface',
         'Cavity_Volume', 'CavityNum', 'LongAxis', 'ShortAxis',
         'Wall_Thickness', 'Sphericity', 'Scatt_Mean', 'Scatt_STD']


def load_frozen_labels():
    """冻结ICC模型打全部类器官, 返回 {(Well,FillID,tag): final 0-3}"""
    with open(os.path.join(ROOT, 'model', 'Kmeans-scatt.pickle'), 'rb') as f:
        pkg = pickle.load(f)
    km, sc, r2f = pkg['kmeans'], pkg['scaler'], pkg['raw_to_final']
    out = {}
    for b in TAGS:
        df = pd.read_csv(os.path.join(PSD, f'organoids_{b}.csv'))
        X = df[RAW11].fillna(0).astype(float).values
        raw = km.predict(sc.transform(X))
        for (w, fid), c in zip(zip(df['Well'], df['FillID']), [r2f[r] for r in raw]):
            out[(str(w), int(fid), b)] = int(c)
    return out


def build_am(well, tag, labels, hdr_tpl):
    """分割 nii -> FillID -> 聚类值 1-4 的 byte 体数据 .am"""
    seg = np.asarray(nib.load(os.path.join(
        BASE, f'FXN_{tag}_seg', f'{well}_1.nii.gz')).get_fdata(), dtype=np.uint8)
    seg = np.transpose(seg, (1, 0, 2))               # (512,800,800) 已验证轴序
    labeled, num = ndimage.label(seg > 0)
    del seg

    vol = np.zeros_like(labeled, dtype=np.uint8)
    n_hit = 0
    for fid in range(1, num + 1):
        c = labels.get((well, fid, tag))
        if c is not None:
            vol[labeled == fid] = c + 1              # 0-3 -> 1-4
            n_hit += 1
    del labeled
    n_label = int(np.unique(vol).size - 1)           # 非零标签种类数(patch N)

    hdr = hdr_tpl.replace(f'B9_{tag}'.encode(), f'{well}_{tag}'.encode())
    p = os.path.join(OUT_DIR, f'{well}-files',
                     f'{well}_{tag}_Unified_Labels.tif.am')
    with open(p, 'wb') as f:
        f.write(hdr)
        f.write(np.ascontiguousarray(vol).tobytes(order='C'))
        f.write(b'\n')
    return n_label, n_hit, num


def build_hx(well, n_by_tag):
    """从 ICC cluster_amira 的 B9.hx 模板生成: 删 selectTriangles -> 替换孔名"""
    lines = open(os.path.join(ICC_CA, 'B9.hx'), encoding='utf-8',
                 errors='ignore').read().splitlines()
    lines = [l for l in lines if 'selectTriangles' not in l]
    out, seen = [], 0
    for l in lines:
        if 'patch setMinMax 0' in l:
            name = 'Surface View' if seen == 0 else f'Surface View({seen + 1})'
            l = f'"{name}" patch setMinMax 0 {n_by_tag[TAGS[seen]]}'
            seen += 1
        out.append(l.replace('B9', well))
    p = os.path.join(OUT_DIR, f'{well}.hx')
    open(p, 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    return p


def main():
    wells = sys.argv[1:]
    if not wells:
        wells = sorted(f[:-len('_1.nii.gz')]
                       for f in os.listdir(os.path.join(BASE, f'FXN_{TAGS[0]}_seg'))
                       if f.endswith('_1.nii.gz'))
    print('待处理孔:', wells)
    os.makedirs(OUT_DIR, exist_ok=True)
    labels = load_frozen_labels()

    hdr_tpls = {}
    for tag in TAGS:  # ICC label .am 头部(byte Lattice)作模板
        src = os.path.join(ICC_CA, 'B9-files', f'B9_{tag}_Unified_Labels.tif.am')
        raw = open(src, 'rb').read()
        i = raw.find(HDR_MARKER)
        assert i > 0
        hdr_tpls[tag] = raw[:i + len(HDR_MARKER)]

    for well in wells:
        fdir = os.path.join(OUT_DIR, f'{well}-files')
        os.makedirs(fdir, exist_ok=True)
        for cm in COLORMAPS:
            dst = os.path.join(fdir, cm)
            if not os.path.exists(dst):
                shutil.copyfile(os.path.join(ICC_CA, 'B9-files', cm), dst)
        n_by_tag = {}
        for tag in TAGS:
            n_by_tag[tag], n_hit, num = build_am(well, tag, labels, hdr_tpls[tag])
            print(f'  {well}_{tag}: 连通域 {num}, 上色 {n_hit}, 类别数 {n_by_tag[tag]}',
                  flush=True)
        print('✅', build_hx(well, n_by_tag))


if __name__ == '__main__':
    main()
