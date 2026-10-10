# ============================================================
# GC032-STUNet — Step A: 全量测量(72 掩膜) + GC scatt_mat OAC
# 与 gc032_stepA_measure.py 完全同口径(ICC 公式), 仅换分割来源:
#   掩码: GC032-STUNet/{20241101,20241105}/seg/<Well>.nii.gz
#   scatt: GC032_P5/{20241101,20241105}/scatt_mat (OCT 数据与分割无关, 沿用)
# 输出: psd_pipeline/output_gc032_stunet/organoids_{0701,0703}.csv
# ============================================================
import os, sys, glob, gc
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.io import loadmat
from scipy import ndimage
from skimage.measure import label as sk_label
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.join(ROOT, 'GC032-STUNet')
SCATT_DIRS = {'20241101': os.path.join(ROOT, 'GC032_P5', '20241101', 'scatt_mat'),
              '20241105': os.path.join(ROOT, 'GC032_P5', '20241105', 'scatt_mat')}
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output_gc032_stunet')
os.makedirs(OUT_DIR, exist_ok=True)

DAYS = [('20241101', '0701'), ('20241105', '0703')]
MIN_VOLUME = 50
SCATT_KEY_CANDS = ['Data_scatt', 'data_scatt']


def compute_surface_proxy(raw_crop):
    """原始(未填充)掩膜 Chebyshev 距背景<=2 的体素带(ICC 口径)。"""
    eroded = ndimage.binary_erosion(raw_crop, structure=np.ones((5, 5, 5), bool))
    return float(np.count_nonzero(raw_crop & (~eroded)))


def process_one_well(seg_path, scatt_path, well_id, day_suf):
    seg = np.asarray(nib.load(seg_path).get_fdata(), dtype=np.uint8)
    seg = np.transpose(seg, (1, 0, 2))
    assert seg.shape == (512, 800, 800), f'unexpected seg shape {seg.shape}'

    mat = loadmat(scatt_path)
    scatt = None
    for k in SCATT_KEY_CANDS:
        if k in mat:
            scatt = mat[k].astype(np.float32)
            break
    assert scatt is not None, f'no scatt key in {scatt_path}'
    assert scatt.shape == seg.shape, f'scatt {scatt.shape} vs seg {seg.shape}'

    labeled, num = ndimage.label(seg > 0)
    slices = ndimage.find_objects(labeled)
    rows = []
    shape = seg.shape
    del seg
    gc.collect()

    for fid in range(1, num + 1):
        sl = slices[fid - 1]
        if sl is None:
            continue
        crop_lab = labeled[sl]
        raw_mask = (crop_lab == fid)
        if not raw_mask.any():
            continue
        try:
            fill_mask = ndimage.binary_fill_holes(raw_mask)
        except Exception:
            fill_mask = raw_mask
        volume_fill = int(fill_mask.sum())
        if volume_fill < MIN_VOLUME:
            continue
        volume_raw = int(raw_mask.sum())

        cavity_mask = fill_mask & (~raw_mask)
        cavity_volume = int(cavity_mask.sum())
        _, cavity_num = sk_label(cavity_mask, connectivity=3, return_num=True)

        surface = compute_surface_proxy(raw_mask)
        dz = sl[0].stop - sl[0].start
        dy = sl[1].stop - sl[1].start
        dx = sl[2].stop - sl[2].start
        long_axis = float(np.sqrt(3) * dy)   # ICC 口径(1330/1330 验证)
        short_axis = float(min(dz, dy, dx))
        wall_thickness = volume_raw / (surface + 1e-6)
        sphericity = min(5.0, (np.pi ** (1 / 3)) * ((6 * volume_fill) ** (2 / 3)) / (surface + 1e-6))

        sc_vals = scatt[sl][fill_mask]
        scatt_mean = int(round(float(sc_vals.mean()))) if sc_vals.size else 0
        scatt_std = int(round(float(sc_vals.std()))) if sc_vals.size else 0

        border = (sl[0].start == 0 or sl[1].start == 0 or sl[2].start == 0 or
                  sl[0].stop == shape[0] or sl[1].stop == shape[1] or sl[2].stop == shape[2])

        rows.append({
            'Index': f'{well_id}_{day_suf}_{fid}',
            'Well': well_id, 'Day': 'D3' if day_suf == '0701' else 'D5', 'FillID': fid,
            'Organoids_Volume': volume_raw,
            'Organoids_Volume_Fill': volume_fill,
            'Organoids_Surface': round(surface, 2),
            'Cavity_Volume': cavity_volume,
            'CavityNum': cavity_num,
            'LongAxis': round(long_axis, 6),
            'ShortAxis': round(short_axis, 6),
            'Wall_Thickness': round(wall_thickness, 4),
            'Sphericity': round(sphericity, 4),
            'Scatt_Mean': scatt_mean,
            'Scatt_STD': scatt_std,
            'BorderTouch': bool(border),
        })
    return rows


def main():
    for folder, day_suf in DAYS:
        seg_files = sorted(glob.glob(os.path.join(BASE_DIR, folder, 'seg', '*.nii.gz')))
        scatt_dir = SCATT_DIRS[folder]
        print(f'\n[{folder} -> {day_suf}] seg files: {len(seg_files)}')

        all_rows = []
        for seg_path in tqdm(seg_files, desc=day_suf):
            well_id = os.path.basename(seg_path).replace('.nii.gz', '')
            scatt_path = os.path.join(scatt_dir, f'{well_id}_{day_suf}_scatt.mat')
            if not os.path.exists(scatt_path):
                print(f'  [ABORT] missing scatt_mat for {well_id}: {scatt_path}')
                sys.exit(1)
            all_rows.extend(process_one_well(seg_path, scatt_path, well_id, day_suf))
            gc.collect()

        df = pd.DataFrame(all_rows)
        out_csv = os.path.join(OUT_DIR, f'organoids_{day_suf}.csv')
        df.to_csv(out_csv, index=False)
        print(f'  [Done] {day_suf}: {len(df)} organoids, {df["Well"].nunique()} wells -> {out_csv}')
        print(df[['Organoids_Volume_Fill', 'Sphericity', 'Scatt_Mean', 'Scatt_STD']].describe().round(2))


if __name__ == '__main__':
    main()
