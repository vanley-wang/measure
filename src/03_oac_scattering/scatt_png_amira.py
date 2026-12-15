# -*- coding: utf-8 -*-
# 从 scatt_amira 的 tif.am (= scatt×fill, 作者数据链已逐体素验证) 批量生成
# 作者风格 OAC 体渲染 PNG(numpy DRR, VTK 本机不可信勿用)
# 配方(2026-10-26 按 B2_0701/B9_0703/C3_0701 与作者 scatt_png 色相直方图校准):
#   gaussian_filter σ=1 → 正交投影旋转 → idx=clip(v/W*255), W=3000
#   → 前向合成累积(带透明度衰减的 DRR): C+=T·(a·c), A+=T·a, T=1-A
#   a = a_lut[idx]·0.45; 相机四元数 (0.135844,0.231493,-0.963306,2.40488)
#   色相 R/G/B 误差 ≤0.07(B9/C3 几乎为 0)
# 输出: <scatt_amira 同级>/scatt_png_batch/{well}_{tag}.png (3000×3000)
import argparse
import os

import numpy as np
from PIL import Image
from scipy.ndimage import affine_transform, gaussian_filter

BASE = os.path.join('Data', 'FXN_2023_new（ICC）')
DEFAULT_AM_DIR = os.path.join(BASE, 'scatt_amira')
DEFAULT_OUT = os.path.join(BASE, 'scatt_png_batch')
TAGS = ['0701', '0703']
HDR_MARKER = b'# Data section follows\n@1\n'
CLIM = (0.0, 3000.0)
ALPHA_SCALE = 0.45
SIGMA = 1
OUTPUT_SIZE = 3000
_QUAT = (0.135844, 0.231493, -0.963306, 2.40488)


def quat_rotate(v, q):
    x, y, z, th = q
    n = np.sqrt(x * x + y * y + z * z)
    x, y, z = x / n, y / n, z / n
    v = np.asarray(v, float)
    return (v * np.cos(th) + np.cross([x, y, z], v) * np.sin(th)
            + np.array([x, y, z]) * (np.dot([x, y, z], v) * (1 - np.cos(th))))


def load_colormap(am_dir):
    path = os.path.join(am_dir, 'Attenuation coef-files', 'physics.icol.am')
    txt = open(path, encoding='utf-8', errors='ignore').read().split('@1')[-1]
    rows = [l.split() for l in txt.strip().splitlines()
            if l.strip() and not l.strip().startswith('#')]
    return np.array(rows, dtype=np.float32)


def load_volume(am_dir, well, tag):
    p = os.path.join(am_dir, f'{well}-files', f'{well}_{tag}.tif.am')
    raw = open(p, 'rb').read()
    i = raw.find(HDR_MARKER) + len(HDR_MARKER)
    return np.frombuffer(raw[i:-1], dtype=np.float32).reshape(512, 800, 800)


def drr(vol, rgba, alpha_scale):
    # Amira 世界 (x,y,z) = 数组轴 (a2,a1,a0) → 分量取反序
    w2a = lambda v: np.array([v[2], v[1], v[0]])
    ray = -w2a(quat_rotate((0, 0, 1), _QUAT))       # 相机->焦点方向
    ray /= np.linalg.norm(ray)
    up = w2a(quat_rotate((0, 1, 0), _QUAT))
    up = up - np.dot(up, ray) * ray
    up /= np.linalg.norm(up)
    right = np.cross(up, ray)
    right /= np.linalg.norm(right)

    sh = np.array(vol.shape, float)
    c_in = (sh - 1) / 2.0
    corners = np.array([[i, j, k] for i in (0, sh[0] - 1) for j in (0, sh[1] - 1)
                        for k in (0, sh[2] - 1)]) - c_in
    pw, ph, pd = corners @ right, corners @ up, corners @ ray
    pad = 5
    ni = int(np.ceil(pw.max() - pw.min())) + 1 + 2 * pad
    nj = int(np.ceil(ph.max() - ph.min())) + 1 + 2 * pad
    nk = int(np.ceil(pd.max() - pd.min())) + 1

    M = np.column_stack([ray, up, right])
    origin = np.array([pd.min() - pad, ph.min() - pad, pw.min() - pad])
    offset = c_in + M @ origin
    rot = affine_transform(vol, M, offset=offset, output_shape=(nk, nj, ni),
                           order=1, mode='constant', cval=0.0, prefilter=False)

    idx = np.clip((rot - CLIM[0]) / (CLIM[1] - CLIM[0]) * 255.0,
                  0, 255).astype(np.int32)
    c_lut, a_lut = rgba[:, :3], rgba[:, 3]
    a = a_lut[idx] * alpha_scale
    # 前向合成 DRR: C += T·(a·c), A += T·a, T = 1-A (核心红橙不过曝, 边缘蓝晕保留)
    acc = np.zeros((nj, ni, 3), np.float32)
    opacity = np.zeros((nj, ni), np.float32)
    for k in range(nk):
        trans = 1.0 - opacity
        acc += trans[..., None] * (a[k][..., None] * c_lut[idx[k]])
        opacity += trans * a[k]
    return acc


def render(well, tag, am_dir, out_dir, rgba):
    vol = load_volume(am_dir, well, tag)
    m = vol > 0
    keep = [np.where(m.any(axis=tuple(a for a in range(3) if a != ax)))[0][[0, -1]]
            for ax in range(3)]
    del m
    sl = tuple(slice(max(0, k[0] - 16), min(vol.shape[i], k[1] + 17))
               for i, k in enumerate(keep))
    vol = np.ascontiguousarray(vol[sl])
    vol = gaussian_filter(vol, SIGMA)
    img = drr(vol, rgba, ALPHA_SCALE)
    del vol
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f'{well}_{tag}.png')
    img8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(img8, 'RGB').resize((OUTPUT_SIZE, OUTPUT_SIZE),
                                        Image.LANCZOS).save(out)
    print(f'  [OK] {well}_{tag} -> {out}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('wells', nargs='*')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--am-dir', default=DEFAULT_AM_DIR)
    ap.add_argument('--out-dir', default=DEFAULT_OUT)
    args = ap.parse_args()
    wells = args.wells
    if not wells:
        wells = sorted(f[:-3] for f in os.listdir(args.am_dir)
                       if f.endswith('.hx') and ' ' not in f
                       and f[:-3] not in {'Icaritin', 'gray_scatt'})
    rgba = load_colormap(args.am_dir)
    for well in wells:
        for tag in TAGS:
            out = os.path.join(args.out_dir, f'{well}_{tag}.png')
            if not args.force and os.path.exists(out):
                continue
            render(well, tag, args.am_dir, args.out_dir, rgba)


if __name__ == '__main__':
    main()
