# -*- coding: utf-8 -*-
# ============================================================
# cluster_png 渲染 (仿论文图4-4: 四色三维聚类渲染, 黑底)
#   MedNext_FXN_2023: 掩码 FXN_{0701,0703}_seg/<Well>_1.nii.gz (二值)
#                     标签 = 冻结 ICC Kmeans-scatt.pickle (与数字管线一致)
#   GC032_P5:         掩码 {20241101,20241105}/seg/<Well>.nii.gz (二值)
#                     标签 = organoids_gcplot_labeled.csv (GC锚定四色标签)
# 每个孔一张 PNG, 存 <数据集>/cluster_png/<Well>_<Day>.png
# 体素: 横向 5 μm/px; 掩码 transpose(1,0,2)→(512,800,800) 已验证轴序
# ============================================================
import os, glob, pickle, warnings
import numpy as np
import pandas as pd
import nibabel as nib
from PIL import Image
from scipy import ndimage
from skimage.measure import marching_cubes
import pyvista as pv

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DOWNSAMPLE = 2
OUTPUT_SIZE = 2600

CLUSTER_COLORS = {
    0: np.array([220, 24, 24], dtype=np.float32),    # 红 大囊状
    1: np.array([242, 217, 24], dtype=np.float32),   # 黄 过渡
    2: np.array([0, 214, 42], dtype=np.float32),     # 绿 小实心
    3: np.array([59, 59, 247], dtype=np.float32),    # 蓝 高散射受损
}
SPECULAR, SPECULAR_POWER = 0.5, 15
RAW11 = ['Organoids_Volume', 'Organoids_Volume_Fill', 'Organoids_Surface',
         'Cavity_Volume', 'CavityNum', 'LongAxis', 'ShortAxis',
         'Wall_Thickness', 'Sphericity', 'Scatt_Mean', 'Scatt_STD']


def fxn_labels():
    """MedNext_FXN_2023 全部类器官的冻结ICC标签, key=(Well,FillID,batch尾号)"""
    with open(os.path.join(ROOT, 'model', 'Kmeans-scatt.pickle'), 'rb') as f:
        pkg = pickle.load(f)
    km, sc, r2f = pkg['kmeans'], pkg['scaler'], pkg['raw_to_final']
    out = {}
    for b in ['0701', '0703']:
        df = pd.read_csv(os.path.join(HERE, 'output_mednext2', f'organoids_{b}.csv'))
        X = df[RAW11].fillna(0).astype(float).values
        raw = km.predict(sc.transform(X))
        lab = [r2f[r] for r in raw]
        for (w, fid), c in zip(zip(df['Well'], df['FillID']), lab):
            out[(str(w), int(fid), b)] = int(c)
    return out


def gc_labels():
    """GC032 冻结K6标签 (与数字管线同一模型), key=(Well,FillID,batch)
    键必须含批次: 两天的 FillID 会撞号, 否则 Day5 覆盖 Day3 导致错色"""
    out = {}
    for b in ['0701', '0703']:
        df = pd.read_csv(os.path.join(HERE, 'output_gc032', f'organoids_{b}.csv'))
        X = df[RAW11].fillna(0).astype(float).values
        with open(os.path.join(ROOT, 'model', 'Kmeans-scatt.pickle'), 'rb') as f:
            pkg = pickle.load(f)
        raw = pkg['kmeans'].predict(pkg['scaler'].transform(X))
        lab = [pkg['raw_to_final'][r] for r in raw]
        for (w, fid), c in zip(zip(df['Well'], df['FillID']), lab):
            out[(str(w), int(fid), b)] = int(c)
    return out


def render_well(label_vol, id_to_cluster):
    """渲染单孔四色图; 返回 np.ndarray (H,W,3) 或 None"""
    meshes = []
    for cid in range(4):
        oids = [oid for oid, c in id_to_cluster.items() if c == cid]
        if not oids:
            continue
        mask = np.isin(label_vol, oids)
        if not mask.any():
            continue
        m = ndimage.zoom(mask.astype(np.float32), 1.0 / DOWNSAMPLE, order=1)
        try:
            verts, faces, _, _ = marching_cubes(m, level=0.5)
        except ValueError:
            continue
        verts *= DOWNSAMPLE
        verts = verts[:, [2, 1, 0]]           # (z,y,x)->(x,y,z)
        pv_faces = np.hstack([np.full((len(faces), 1), 3), faces]).flatten()
        meshes.append((pv.PolyData(verts, pv_faces), CLUSTER_COLORS[cid]))
    if not meshes:
        return None

    all_pts = np.vstack([m.points for m, _ in meshes])
    center = all_pts.mean(axis=0)
    bounds = np.ptp(all_pts, axis=0).max()

    p = pv.Plotter(off_screen=True, window_size=[OUTPUT_SIZE, OUTPUT_SIZE])
    p.set_background('black')
    for mesh, color in meshes:
        p.add_mesh(mesh, color=color / 255.0, show_edges=False,
                   smooth_shading=True, specular=SPECULAR,
                   specular_power=SPECULAR_POWER)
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
    return img


def render_dataset(name, seg_dir, suffix, labels, labels_key, out_root):
    """遍历 seg_dir 全部掩码, 每孔渲染一张 PNG"""
    out_dir = os.path.join(out_root, 'cluster_png')
    os.makedirs(out_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(ROOT, seg_dir, f'*{suffix}.nii.gz')))
    print(f'  掩码 {len(paths)} 个')
    for path in paths:
        well = os.path.basename(path)[:-(len(suffix) + 7)]
        path_day = 'Day3' if '0701' in seg_dir or '20241101' in seg_dir else 'Day5'
        fp = os.path.join(out_dir, f'{well}_{path_day}.png')
        if os.path.exists(fp):
            print(f'  [跳过-已存在] {well} {path_day}')
            continue
        seg = np.asarray(nib.load(path).get_fdata(), dtype=np.uint8)
        seg = np.transpose(seg, (1, 0, 2))          # (512,800,800) 已验证轴序
        labeled, num = ndimage.label(seg > 0)
        del seg
        id_map = {}
        for fid in range(1, num + 1):
            key = labels_key(well, fid)
            if key in labels:
                id_map[fid] = labels[key]
        img = render_well(labeled, id_map)
        del labeled
        if img is None:
            print(f'  [失败] {well} {path_day}')
            continue
        Image.fromarray(img).save(fp)
        comp = pd.Series(list(id_map.values())).value_counts(normalize=True).sort_index()
        print(f'  [OK] {well} {path_day}: {len(id_map)} organoids  ' +
              ', '.join(f'C{c}:{v*100:.1f}%' for c, v in comp.items()))


if __name__ == '__main__':
    print('=== MedNext_FXN_2023 (冻结ICC标签) ===')
    fxn = fxn_labels()
    for day, (seg_dir, batch) in {'Day3': ('MedNext_FXN_2023/FXN_0701_seg', '0701'),
                                  'Day5': ('MedNext_FXN_2023/FXN_0703_seg', '0703')}.items():
        render_dataset('FXN', seg_dir, '_1', fxn,
                       lambda w, f, b=batch: (w, f, b),
                       os.path.join(ROOT, 'MedNext_FXN_2023'))

    print('=== GC032_P5 (冻结ICC K6标签) ===')
    gc = gc_labels()
    for day, (seg_dir, batch) in {'Day3': ('GC032_P5/20241101/seg', '0701'),
                                  'Day5': ('GC032_P5/20241105/seg', '0703')}.items():
        render_dataset('GC032', seg_dir, '', gc,
                       lambda w, f, b=batch: (w, f, b),
                       os.path.join(ROOT, 'GC032_P5'))
    print('[Done]')
