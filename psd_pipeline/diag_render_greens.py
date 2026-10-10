# -*- coding: utf-8 -*-
# 调试渲染: D5 只给 FillID {126,621,217} 亮绿色, 其余器官暗灰, 相机与正式渲染完全一致
import os, sys, pickle, warnings
import numpy as np
import nibabel as nib
from PIL import Image
from scipy import ndimage
from skimage.measure import marching_cubes
import pyvista as pv

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from cluster_png_render import DOWNSAMPLE, OUTPUT_SIZE, SPECULAR, SPECULAR_POWER

FOCUS = [126, 621, 217]
seg = np.asarray(nib.load(os.path.join(ROOT, 'GC032_P5/20241101/seg/D5.nii.gz')).get_fdata(), dtype=np.uint8)
seg = np.transpose(seg, (1, 0, 2))
labeled, num = ndimage.label(seg > 0)
del seg

meshes = []
all_pts_all = []
# 先算全孔中心/尺度(与正式渲染一致): 全部>=50体素器官
csv_ids = set()
import pandas as pd
df = pd.read_csv(os.path.join(HERE, 'output_gc032', 'organoids_0701.csv'))
csv_ids = set(df[df.Well == 'D5'].FillID.astype(int))

for pass_all in (True, False):
    pass
# 全孔网格点用于相机(灰色简化: 只算点即可)
ids_all = sorted(csv_ids)
pts_list = []
for fid in ids_all:
    m = (labeled == fid)
    if not m.any():
        continue
    m = ndimage.zoom(m.astype(np.float32), 1.0 / DOWNSAMPLE, order=1)
    try:
        verts, faces, _, _ = marching_cubes(m, level=0.5)
    except ValueError:
        continue
    verts *= DOWNSAMPLE
    pts_list.append(verts[:, [2, 1, 0]])
all_pts = np.vstack(pts_list)
center = all_pts.mean(axis=0)
bounds = np.ptp(all_pts, axis=0).max()
del pts_list

GREEN = np.array([0, 214, 42], dtype=np.float32)
GRAY = np.array([90, 90, 90], dtype=np.float32)
for fid in ids_all:
    m = (labeled == fid)
    if not m.any():
        continue
    md = ndimage.zoom(m.astype(np.float32), 1.0 / DOWNSAMPLE, order=1)
    try:
        verts, faces, _, _ = marching_cubes(md, level=0.5)
    except ValueError:
        continue
    verts *= DOWNSAMPLE
    verts = verts[:, [2, 1, 0]]
    pv_faces = np.hstack([np.full((len(faces), 1), 3), faces]).flatten()
    color = GREEN if fid in FOCUS else GRAY
    meshes.append((pv.PolyData(verts, pv_faces), color))

p = pv.Plotter(off_screen=True, window_size=[OUTPUT_SIZE, OUTPUT_SIZE])
p.set_background('black')
for mesh, color in meshes:
    p.add_mesh(mesh, color=color / 255.0, show_edges=False, smooth_shading=True,
               specular=SPECULAR, specular_power=SPECULAR_POWER)
p.remove_all_lights()
p.add_light(pv.Light(position=(center[0] + 300, center[1] - 400, center[2] + 500),
                     focal_point=center, color='white', intensity=1.0))
p.add_light(pv.Light(position=(center[0] - 300, center[1] + 400, center[2] + 300),
                     focal_point=center, color='white', intensity=0.4))
p.camera.position = (center[0], center[1], center[2] + bounds * 2.5)
p.camera.focal_point = center
p.camera.view_up = (0, -1, 0)
p.camera.zoom(0.8)
p.camera.enable_parallel_projection()
img = p.screenshot()
p.close()
out = os.path.join(HERE, 'output_gc032', '_debug_D5_greens_only.png')
Image.fromarray(img).save(out)
print('saved', out)
