# -*- coding: utf-8 -*-
# 诊断 v2: 接触检测用全局坐标(带pad), 避免crop截断
import numpy as np, nibabel as nib, sys, pickle
import pandas as pd
from scipy import ndimage
sys.stdout.reconfigure(encoding='utf-8')
st3 = np.ones((3, 3, 3), bool)
PAD = 6

pkg = pickle.load(open('model/Kmeans-scatt.pickle', 'rb'))
RAW11 = ['Organoids_Volume', 'Organoids_Volume_Fill', 'Organoids_Surface', 'Cavity_Volume', 'CavityNum',
         'LongAxis', 'ShortAxis', 'Wall_Thickness', 'Sphericity', 'Scatt_Mean', 'Scatt_STD']


def global_crop(labeled, sl, pad=PAD):
    z0 = max(0, sl[0].start - pad); z1 = min(labeled.shape[0], sl[0].stop + pad)
    y0 = max(0, sl[1].start - pad); y1 = min(labeled.shape[1], sl[1].stop + pad)
    x0 = max(0, sl[2].start - pad); x1 = min(labeled.shape[2], sl[2].stop + pad)
    return labeled[z0:z1, y0:y1, x0:x1], (z0, y0, x0)


for well, folder, day in [('D5', '20241101', '0701'), ('E4', '20241101', '0701')]:
    seg = np.asarray(nib.load(f'GC032_P5/{folder}/seg/{well}.nii.gz').get_fdata(), dtype=np.uint8)
    seg = np.transpose(seg, (1, 0, 2))
    labeled, num = ndimage.label(seg > 0)
    slices = ndimage.find_objects(labeled)
    del seg

    print(f'===== {well} Day3 =====')
    df = pd.read_csv(f'psd_pipeline/output_gc032/organoids_{day}.csv')
    dfw = df[df.Well == well].copy()
    X = dfw[RAW11].fillna(0).astype(float).values
    dfw['lab'] = [pkg['raw_to_final'][int(r)] for r in pkg['kmeans'].predict(pkg['scaler'].transform(X))]
    big_green = dfw[(dfw.lab == 2) & (dfw.Organoids_Volume_Fill > 3000)]

    ginfo = {}
    for _, r in big_green.iterrows():
        fid = int(r.FillID)
        sl = slices[fid - 1]
        crop, off = global_crop(labeled, sl)
        m = (crop == fid)
        ginfo[fid] = (crop, m, off, sl)
        pockets = []
        for rad in (1, 2, 3):
            d = ndimage.binary_dilation(m, st3, iterations=rad)
            pocket = int((ndimage.binary_fill_holes(d) & ~d).sum())
            pockets.append(pocket)
        print(f'  绿{fid:5d} Vol={int(r.Organoids_Volume_Fill):6d} 腔={int(r.Cavity_Volume)} 膨胀1/2/3内腔={pockets}')

    ids = sorted(ginfo)
    print('--- 测试A: 大绿球两两最小间隔(体素) ---')
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            crop_a, m_a, _, _ = ginfo[a]
            crop_b, m_b, _, _ = ginfo[b]
            # 全局坐标下统一到 a 的 crop(含pad6) 判断
            sl_b = slices[b - 1]
            # 用全局数组直接判断: 膨胀a(在其crop内pad足够) 后是否碰 b
            crop, m_a, off, sl_a = ginfo[a]
            d = ndimage.binary_dilation(m_a, st3)
            hits = np.unique(crop[d & (crop > 0) & (crop != a)])
            gap = 1 if b in hits else None
            if gap is None:
                d2 = ndimage.binary_dilation(m_a, st3, iterations=2)
                hits2 = np.unique(crop[d2 & (crop > 0) & (crop != a)])
                gap = 2 if b in hits2 else '>2'
            print(f'  {a} 与 {b}: 间隔{gap}体素')

    print('--- 测试C: 接触 vs 孤立 的有腔率 (VolFill>2000) ---')
    cand = dfw[dfw.Organoids_Volume_Fill > 2000]
    touching, alone = [], []
    for _, r in cand.iterrows():
        fid = int(r.FillID)
        crop, m, off, sl = ginfo.get(fid, (None, None, None, None))
        if m is None:
            sl = slices[fid - 1]
            crop, off = global_crop(labeled, sl)
            m = (crop == fid)
        d1 = ndimage.binary_dilation(m, st3)
        neigh = [int(x) for x in np.unique(crop[d1 & (crop > 0) & (crop != fid)])]
        (touching if neigh else alone).append((fid, int(r.Cavity_Volume), int(r.Organoids_Volume_Fill), neigh[:3]))
    tc = [t for t in touching if t[1] > 0]
    ac = [t for t in alone if t[1] > 0]
    print(f'  接触: n={len(touching)} 有腔={len(tc)} ({100*len(tc)/max(1,len(touching)):.0f}%)  明细(着色=腔体素):')
    for t in sorted(touching, key=lambda x: -x[2])[:12]:
        print(f'    FillID={t[0]} Vol={t[2]} 腔={t[1]} 邻居={t[3]}')
    print(f'  孤立: n={len(alone)} 有腔={len(ac)} ({100*len(ac)/max(1,len(alone)):.0f}%)')
    for t in sorted(alone, key=lambda x: -x[2])[:6]:
        print(f'    FillID={t[0]} Vol={t[2]} 腔={t[1]}')
    del labeled
