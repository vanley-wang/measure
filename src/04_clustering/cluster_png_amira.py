# -*- coding: utf-8 -*-
# 从 ICC cluster_amira 的 Unified_Labels.tif.am 批量渲染四色聚类 PNG
#   (与 {well}.hx 在 Amira 里看到的是同一份数据, 用于论文配图批量生成)
# 风格基准: 作者 Data/FXN_2023_new（ICC）/cluster_png/*.png
#   = 全分辨率块状表面(体素台阶感) + 平直着色 + 黑底 + 透视投影
#   相机取 B9.hx 的作者参数(quaternion/position/height angle)
# 输出: Data/FXN_2023_new（ICC）/cluster_png_batch/{well}_{tag}.png
import argparse
import os

import numpy as np
import pyvista as pv
from PIL import Image
from skimage.measure import marching_cubes

BASE_ICC = os.path.join('Data', 'FXN_2023_new（ICC）')
OUT_DIR = os.path.join(BASE_ICC, 'cluster_png_batch')
TAGS = ['0701', '0703']
HDR_MARKER = b'# Data section follows\n@1\n'

# Unified_Labels 值 1-4 = 红黄绿蓝 (cluster_Amira.py 的 CLUSTER_TO_LABEL_MAP)
LABEL_COLORS = {
    1: np.array([220, 24, 24], dtype=np.float32),    # 红 Cluster0 大囊状
    2: np.array([242, 217, 24], dtype=np.float32),   # 黄 Cluster1 大实心
    3: np.array([0, 214, 42], dtype=np.float32),     # 绿 Cluster2 小实心
    4: np.array([59, 59, 247], dtype=np.float32),    # 蓝 Cluster3 极小致密
}
OUTPUT_SIZE = 3000

# B9.hx 作者相机: orientation (x,y,z,angle_rad), position, focal distance
_CAM_QUAT = (-0.0663045, -0.0740663, -0.995047, 4.51124)
_CAM_POS = np.array([480.212, 320.245, 856.82])
_CAM_FOCAL_DIST = 739.447
_CAM_VIEW_ANGLE = 2 * 44.9023  # Amira heightAngle 是半角, pyvista 是全角


def quat_rotate(v, q):
    x, y, z, th = q
    n = np.sqrt(x * x + y * y + z * z)
    x, y, z = x / n, y / n, z / n
    v = np.asarray(v, float)
    return (v * np.cos(th) + np.cross([x, y, z], v) * np.sin(th)
            + np.array([x, y, z]) * (np.dot([x, y, z], v) * (1 - np.cos(th))))


def load_labels_am(well, tag, am_dir=None):
    am_dir = am_dir or os.path.join(BASE_ICC, 'cluster_amira')
    p = os.path.join(am_dir, f'{well}-files',
                     f'{well}_{tag}_Unified_Labels.tif.am')
    raw = open(p, 'rb').read()
    i = raw.find(HDR_MARKER) + len(HDR_MARKER)
    return np.frombuffer(raw[i:-1], dtype=np.uint8).reshape(512, 800, 800)


def render(well, tag, am_dir=None, out_dir=None):
    out_dir = out_dir or OUT_DIR
    vol = load_labels_am(well, tag, am_dir)
    meshes = []
    for v, color in LABEL_COLORS.items():
        mask = vol == v
        if not mask.any():
            continue
        try:
            verts, faces, _, _ = marching_cubes(mask, level=0.5)
        except ValueError:
            continue
        del mask
        verts = verts[:, [2, 1, 0]]  # (z,y,x) -> Amira 世界 (x,y,z)
        pv_faces = np.hstack([np.full((len(faces), 1), 3), faces]).flatten()
        meshes.append((pv.PolyData(verts, pv_faces), color / 255.0))
        del verts, faces
    del vol
    if not meshes:
        print(f'  [WARN] {well}_{tag}: 无有效 mesh')
        return False

    plotter = pv.Plotter(off_screen=True, window_size=[OUTPUT_SIZE, OUTPUT_SIZE])
    plotter.set_background('black')
    plotter.remove_all_lights()
    for mesh, color in meshes:
        plotter.add_mesh(mesh, color=color, show_edges=False,
                         smooth_shading=False, specular=0.3,
                         specular_power=15)
    center = np.vstack([m.points for m, _ in meshes]).mean(axis=0)
    plotter.add_light(pv.Light(light_type='headlight', intensity=1.0))
    plotter.add_light(pv.Light(position=tuple(center + [400, -300, 500]),
                               focal_point=tuple(center), intensity=0.4))

    # 作者相机朝向: 视线 = R@(0,0,-1), 上方向 = R@(0,1,0); 距离按数据范围自适应
    view_dir = quat_rotate((0, 0, -1), _CAM_QUAT)
    up = quat_rotate((0, 1, 0), _CAM_QUAT)
    pts = np.vstack([m.points for m, _ in meshes])
    center = pts.mean(axis=0)
    half_extent = np.ptp(pts, axis=0).max() / 2.0
    dist = half_extent / np.tan(np.radians(_CAM_VIEW_ANGLE / 2)) / 0.72
    cam = plotter.camera
    cam.position = tuple(center - dist * view_dir)
    cam.focal_point = tuple(center)
    cam.up = tuple(up)
    cam.view_angle = _CAM_VIEW_ANGLE
    plotter.reset_camera_clipping_range()

    img = plotter.screenshot()
    plotter.close()
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f'{well}_{tag}.png')
    Image.fromarray(img).save(out)
    print(f'  [OK] {well}_{tag} -> {out}', flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('wells', nargs='*')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--am-dir', default=os.path.join(BASE_ICC, 'cluster_amira'),
                    help='cluster_amira 工程目录(默认 ICC)')
    ap.add_argument('--out-dir', default=OUT_DIR,
                    help='PNG 输出目录(默认 ICC cluster_png_batch)')
    args = ap.parse_args()
    am_dir, out_dir = args.am_dir, args.out_dir
    wells = args.wells
    if not wells:
        wells = sorted(f[:-3] for f in os.listdir(am_dir)
                       if f.endswith('.hx') and ' ' not in f)
    for well in wells:
        for tag in TAGS:
            out = os.path.join(out_dir, f'{well}_{tag}.png')
            if not args.force and os.path.exists(out):
                continue
            render(well, tag, am_dir, out_dir)


if __name__ == '__main__':
    main()
