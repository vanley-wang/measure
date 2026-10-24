# -*- coding: utf-8 -*-
# 试验: 用 numpy 直接实现 Amira Voltex 式体渲染(shading off, gamma=1)
#   = 沿视线方向的前后向 alpha 合成(front-to-back compositing)
# 验证对象: B9_0703, 与作者 Data/FXN_2023_new（ICC）/scatt_png/B9_0703.png 对比
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.image
from scipy.io import loadmat
from scipy.ndimage import affine_transform

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, 'Data', 'FXN_2023_new（ICC）')
OUT = os.path.join(ROOT, 'reports', 'oac_fig', 'amira3d')
CLIM = (0.0, 5000.0)

_QUAT = (0.135844, 0.231493, -0.963306, 2.40488)


def quat_rotate(v, q):
    x, y, z, th = q
    n = np.sqrt(x*x + y*y + z*z)
    x, y, z = x/n, y/n, z/n
    v = np.asarray(v, float)
    return (v*np.cos(th) + np.cross([x, y, z], v)*np.sin(th)
            + np.array([x, y, z])*(np.dot([x, y, z], v)*(1-np.cos(th))))


def load_colormap():
    path = os.path.join(DATA, 'scatt_amira', 'Icaritin-files', 'physics.icol.am')
    txt = open(path, encoding='utf-8', errors='ignore').read().split('@1')[-1]
    rows = [l.split() for l in txt.strip().splitlines()
            if l.strip() and not l.strip().startswith('#')]
    return np.array(rows, dtype=np.float32)


def load_volume(folder, tag, well):
    """作者 tif.am 已验证 = (scatt*(fill>0)).transpose(0,2,1), 直接用同口径"""
    scatt = np.squeeze(loadmat(os.path.join(DATA, folder, 'scatt_mat',
                                            f'{well}_{tag}_scatt.mat'))['data_scatt'])
    fill = np.squeeze(loadmat(os.path.join(DATA, folder, 'seg_fill',
                                           f'{well}_{tag}_fill.mat'))['Data_fill'])
    return (scatt*(fill > 0)).astype(np.float32).transpose(0, 2, 1)


def drr(vol, rgba, view_dir_world, view_up_world, alpha_scale=1.0, mirror=False):
    """正交投影 DRR。数组轴 (a0,a1,a2) 对应 Amira 世界 (z,y,x)→(x=our a2, y=our a1, z=our a0)"""
    # Amira 世界向量 -> 数组轴分量 (a0,a1,a2)
    w2a = lambda v: np.array([v[2], v[1], v[0]])
    cam_dir = w2a(view_dir_world)            # 焦点->相机
    up = w2a(view_up_world)
    ray = -cam_dir / np.linalg.norm(cam_dir)  # 光线行进方向(相机->焦点)
    up = up - np.dot(up, ray)*ray
    up /= np.linalg.norm(up)
    right = np.cross(up, ray)
    right /= np.linalg.norm(right)
    if mirror:
        right = -right

    sh = np.array(vol.shape, float)
    c_in = (sh - 1) / 2.0
    # 输出画布范围: 体积 8 角点在 (right,up) 上的投影范围
    corners = np.array([[i, j, k] for i in (0, sh[0]-1) for j in (0, sh[1]-1)
                        for k in (0, sh[2]-1)]) - c_in
    pw = corners @ right
    ph = corners @ up
    pd = corners @ ray
    ni = int(np.ceil(pw.max() - pw.min())) + 1
    nj = int(np.ceil(ph.max() - ph.min())) + 1
    nk = int(np.ceil(pd.max() - pd.min())) + 1
    pad = 5
    ni += 2*pad; nj += 2*pad

    # 输出(k,j,i) -> 输入坐标: c_in + ray*(k-kc) + up*(j-jc) + right*(i-ic)
    M = np.column_stack([ray, up, right])          # 3x3
    origin = np.array([pd.min()-pad, ph.min()-pad, pw.min()-pad])  # 与 M 列序 (ray,up,right) 一致
    # out(k,j,i) = proj(origin + out) -> in = c_in + M@(out+origin) = M@out + (c_in + M@origin)
    offset = c_in + M @ origin

    rot = affine_transform(vol, M, offset=offset, output_shape=(nk, nj, ni),
                           order=1, mode='constant', cval=0.0, prefilter=False)
    print('render grid (nk,nj,ni) =', rot.shape, ' rot max %.1f  nonzero %.4f'
          % (rot.max(), (rot > 0).mean()))

    idx = np.clip((rot - CLIM[0]) / (CLIM[1]-CLIM[0]) * 255.0, 0, 255).astype(np.int32)
    c_lut = rgba[:, :3]
    a_lut = rgba[:, 3]
    acc_rgb = np.zeros((nj, ni, 3), np.float32)
    for k in range(nk):
        a = a_lut[idx[k]] * alpha_scale
        acc_rgb += a[..., None] * c_lut[idx[k]]      # DRR: 加法投影(无 (1-A) 衰减)
    return acc_rgb


def main(well='B9', tag='0703', folder='FXN_20230703'):
    os.makedirs(OUT, exist_ok=True)
    rgba = load_colormap()
    vol = load_volume(folder, tag, well)
    m = vol > 0
    keep = [np.where(m.any(axis=tuple(a for a in range(3) if a != ax)))[0][[0, -1]]
            for ax in range(3)]
    sl = tuple(slice(max(0, k[0]-16), min(vol.shape[i], k[1]+17))
               for i, k in enumerate(keep))
    vol = np.ascontiguousarray(vol[sl])
    print('vol', vol.shape, 'max', vol.max())

    img = drr(vol, rgba, quat_rotate((0, 0, 1), _QUAT), quat_rotate((0, 1, 0), _QUAT))
    out = os.path.join(OUT, f'_drr_{well}_{tag}.png')
    matplotlib.image.imsave(out, np.clip(img, 0, 1))
    print('saved', out)
    for s in (0.5, 0.25):
        img = drr(vol, rgba, quat_rotate((0, 0, 1), _QUAT), quat_rotate((0, 1, 0), _QUAT),
                  alpha_scale=s)
        out = os.path.join(OUT, f'_drr_{well}_{tag}_a{int(s*100)}.png')
        matplotlib.image.imsave(out, np.clip(img, 0, 1))
        print('saved', out)


if __name__ == '__main__':
    main()
