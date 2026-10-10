# ============================================================
# MedNext v2 — Step A: 全量测量(64 掩码) + ICC scatt_mat OAC
# 口径与论文 ICC 数据 100% 对齐(公式已用 ICC 数据反推验证):
#   LongAxis = sqrt(3)*max(bbox边长)   ShortAxis = min(bbox边长)
#   Surface  = 填充掩膜边界体素数(6连通腐蚀proxy)
#   Wall_Thickness = Vol / Surface     Sphericity = min(5, pi^(1/3)*(6Vf)^(2/3)/Surf)
#   Scatt_*  = 填充掩膜内散射均值/标准差(ICC scatt_mat, 轴序(1,0,2)), round成int
#   过滤     = Volume_Fill >= 50
# 输出: psd_pipeline/output_mednext2/organoids_0701.csv / organoids_0703.csv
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
MED_DIR = os.path.join(ROOT, 'MedNext_FXN_2023')
ICC_DIR = os.path.join(ROOT, 'Data', 'FXN_2023_new（ICC）')
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output_mednext2')
os.makedirs(OUT_DIR, exist_ok=True)

BATCHES = ['FXN_0701', 'FXN_0703']   # 0701=Day3, 0703=Day5
ICC_BATCH = {'FXN_0701': 'FXN_20230701', 'FXN_0703': 'FXN_20230703'}
MIN_VOLUME = 50
SCATT_KEY_CANDS = ['Data_scatt', 'data_scatt']


def compute_surface_proxy(raw_crop):
    """原始(未填充)掩膜的表面带体素数 = Chebyshev 距背景 <=2 的体素
    (等价 5x5x5 侵蚀的边界; 已在 ICC 数据上验证, 小 organoid 精确命中)。"""
    eroded = ndimage.binary_erosion(raw_crop, structure=np.ones((5, 5, 5), bool))
    return float(np.count_nonzero(raw_crop & (~eroded)))


def process_one_well(seg_path, scatt_path, well_id, batch):
    # --- 加载掩膜 (800,512,800) -> 转置为 scatt 坐标系 (512,800,800) ---
    seg = np.asarray(nib.load(seg_path).get_fdata(), dtype=np.uint8)
    seg = np.transpose(seg, (1, 0, 2))
    assert seg.shape == (512, 800, 800), f'unexpected seg shape {seg.shape}'

    # --- 加载 ICC scatt_mat (512,800,800) ---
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
        # ICC 口径(1330/1330 精确验证): LongAxis = sqrt(3) * axis1(bbox) 维
        long_axis = float(np.sqrt(3) * dy)
        short_axis = float(min(dz, dy, dx))
        wall_thickness = volume_raw / (surface + 1e-6)
        sphericity = min(5.0, (np.pi ** (1 / 3)) * ((6 * volume_fill) ** (2 / 3)) / (surface + 1e-6))

        # OAC: 填充掩膜内散射统计(与 ICC scatt.py 同口径), round 成 int
        sc_vals = scatt[sl][fill_mask]
        scatt_mean = int(round(float(sc_vals.mean()))) if sc_vals.size else 0
        scatt_std = int(round(float(sc_vals.std()))) if sc_vals.size else 0

        # 伪影佐证标记: 掩膜是否贴图像边界
        border = (sl[0].start == 0 or sl[1].start == 0 or sl[2].start == 0 or
                  sl[0].stop == shape[0] or sl[1].stop == shape[1] or sl[2].stop == shape[2])

        rows.append({
            'Index': f'{well_id}_{batch[4:]}_{fid}',
            'Well': well_id, 'Batch': batch, 'FillID': fid,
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
    for batch in BATCHES:
        seg_dir = os.path.join(MED_DIR, f'{batch}_seg')
        scatt_dir = os.path.join(ICC_DIR, ICC_BATCH[batch], 'scatt_mat')
        seg_files = sorted(glob.glob(os.path.join(seg_dir, '*.nii.gz')))
        print(f'\n[{batch}] seg files: {len(seg_files)}')

        all_rows = []
        for seg_path in tqdm(seg_files, desc=batch):
            well_id = os.path.basename(seg_path).replace('.nii.gz', '').replace('_1', '')
            scatt_path = os.path.join(scatt_dir, f'{well_id}_{batch[4:]}_scatt.mat')
            if not os.path.exists(scatt_path):
                print(f'  [ABORT] missing scatt_mat for {well_id}: {scatt_path}')
                sys.exit(1)
            rows = process_one_well(seg_path, scatt_path, well_id, batch)
            all_rows.extend(rows)
            gc.collect()

        df = pd.DataFrame(all_rows)
        out_csv = os.path.join(OUT_DIR, f'organoids_{batch[4:]}.csv')
        df.to_csv(out_csv, index=False)
        print(f'  [Done] {batch}: {len(df)} organoids -> {out_csv}')
        print(df[['Organoids_Volume_Fill', 'Sphericity', 'Scatt_Mean', 'Scatt_STD']].describe().round(2))

    # ---- 与 ICC 数据快速分布对照(口径自检) ----
    print(f'\n{"="*60}\n  SELF-CHECK vs ICC (median [P25,P75])\n{"="*60}')
    CF = ['Organoids_Volume_Fill', 'Organoids_Surface', 'Cavity_Volume',
          'LongAxis', 'ShortAxis', 'Wall_Thickness', 'Sphericity',
          'Scatt_Mean', 'Scatt_STD']
    for batch in BATCHES:
        med = pd.read_csv(os.path.join(OUT_DIR, f'organoids_{batch[4:]}.csv'))
        icc_rows = []
        for f in glob.glob(os.path.join(ICC_DIR, ICC_BATCH[batch], 'measure_excel', '*.xlsx')):
            icc_rows.append(pd.read_excel(f))
        icc = pd.concat(icc_rows, ignore_index=True)
        print(f'\n  [{batch}]  MedNext n={len(med)}, ICC n={len(icc)}')
        print(f'  {"Feature":<22s} {"MedNext":>24s} {"ICC":>24s}')
        for c in CF:
            q = med[c].quantile([.25, .5, .75])
            qi = icc[c].quantile([.25, .5, .75])
            print(f'  {c:<22s} {q[.5]:>9.1f} [{q[.25]:>6.1f},{q[.75]:>6.1f}] '
                  f'{qi[.5]:>9.1f} [{qi[.25]:>6.1f},{qi[.75]:>6.1f}]')


if __name__ == '__main__':
    main()
