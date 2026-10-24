# -*- coding: utf-8 -*-
# ============================================================
# OAC 三维体渲染 — 复刻作者 Amira Voltex 观感(图3-3/3-4 的 A2/B2)
#   参数全部取自作者 Amira 工程 Data/FXN_2023_new（ICC）/scatt_amira/Icaritin.hx:
#     体数据  = scatt_mat × seg_fill(Data_fill)  (同 scatt_amira.py 导出的 scatt_seg tif)
#     色标    = physics.icol.am 的 256 级 RGBA(alpha 内嵌, 0-5000 m⁻¹ 映射)
#     相机    = 工程四元数还原(视线≈+z 微倾, view angle 44.9°, 透视)
#     包围盒  = 绿色 (0.137,0.941,0.089), 无光照, gamma=1
#   输出: reports/oac_fig/amira3d/{well}_{tag}.png (黑底, 无色标——色标拼图时另加)
# ============================================================
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import pyvista as pv
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter, find_objects

pv.OFF_SCREEN = True

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'Data', 'FXN_2023_new（ICC）')
OUT = os.path.join(ROOT, 'reports', 'oac_fig', 'amira3d')
DPI_SCALE = 1024                      # 输出 1024×1024(与作者PNG同级)

CLIM = (0.0, 5000.0)                  # Volren color0 setLocalMinMax 0 5000
BOX_COLOR = (0.137, 0.941, 0.089)     # 工程里 setDefaultColor = 绿色包围盒
VIEW_ANGLE = 44.9023                  # setCameraHeightAngle
GAUSS_SIGMA = 1.0                     # 仿 Volume Edit 的轻微平滑(可调)
DOWNSAMPLE = 2                        # 渲染前降采样( speed )

# --- 相机: 由 Icaritin.hx 四元数 (x,y,z,angle=2.40488 rad) 还原 ---
_QUAT = (0.135844, 0.231493, -0.963306, 2.40488)


def _quat_rotate(v, q):
    x, y, z, th = q
    n = np.sqrt(x * x + y * y + z * z)
    x, y, z = x / n, y / n, z / n
    v = np.asarray(v, float)
    return (v * np.cos(th) + np.cross([x, y, z], v) * np.sin(th)
            + np.array([x, y, z]) * (np.dot([x, y, z], v) * (1 - np.cos(th))))


VIEW_DIR = _quat_rotate((0, 0, 1), _QUAT)   # 焦点→相机方向(默认视线经四元数旋转)
VIEW_UP = _quat_rotate((0, 1, 0), _QUAT)


def load_colormap():
    """读 physics.icol.am → (256,4) RGBA"""
    path = os.path.join(DATA, 'scatt_amira', 'Icaritin-files', 'physics.icol.am')
    lines = open(path, encoding='utf-8', errors='ignore').read().split('@1')[-1]
    rows = [l.split() for l in lines.strip().splitlines()
            if l.strip() and not l.strip().startswith('#')]
    return np.array(rows, dtype=np.float32)  # (256,4) rgba 0-1


def load_volume(folder, tag, well):
    scatt = np.squeeze(loadmat(os.path.join(DATA, folder, 'scatt_mat',
                                            f'{well}_{tag}_scatt.mat'))['data_scatt'])
    fill = np.squeeze(loadmat(os.path.join(DATA, folder, 'seg_fill',
                                           f'{well}_{tag}_fill.mat'))['Data_fill'])
    vol = scatt * (fill > 0)
    return vol.astype(np.float32)


def crop_and_down(vol, pad=16, factor=DOWNSAMPLE):
    """分位数裁剪(抗杂散条纹体素撑大bbox): 每轴投影计数 > 0.1%峰值 处裁剪, 再降采样.
    对应作者 Amira 里 Volume Edit 的裁剪步骤"""
    m = (vol > 0)
    idx = []
    for axis in range(3):
        p = m.sum(axis=tuple(a for a in range(3) if a != axis))
        keep = np.where(p > 0.001 * p.max())[0]
        idx.append((max(0, keep[0] - pad), min(vol.shape[axis], keep[-1] + 1 + pad)))
    (z0, z1), (y0, y1), (x0, x1) = idx
    v = vol[z0:z1, y0:y1, x0:x1]
    if factor > 1:
        v = v[::factor, ::factor, ::factor]
    return np.ascontiguousarray(v)


def render(vol, rgba):
    if GAUSS_SIGMA > 0:
        vol = gaussian_filter(vol, GAUSS_SIGMA)

    # 显式 VTK 体渲染管线(离屏软件渲染下 GPU mapper 会静默失败, 用 SmartVolumeMapper)
    from vtkmodules.vtkIOImage import vtkImageImport
    from vtkmodules.vtkCommonDataModel import vtkPiecewiseFunction
    from vtkmodules.vtkRenderingCore import (
        vtkColorTransferFunction, vtkVolume, vtkVolumeProperty)
    from vtkmodules.vtkRenderingVolumeOpenGL2 import vtkSmartVolumeMapper

    v = np.ascontiguousarray(vol.transpose(2, 1, 0), dtype=np.float32)  # x-fastest
    dim = v.shape
    importer = vtkImageImport()
    importer.CopyImportVoidPointer(v, v.nbytes)
    importer.SetDataScalarTypeToFloat()
    importer.SetNumberOfScalarComponents(1)
    importer.SetDataExtent(0, dim[0] - 1, 0, dim[1] - 1, 0, dim[2] - 1)
    importer.SetWholeExtent(0, dim[0] - 1, 0, dim[1] - 1, 0, dim[2] - 1)
    importer.Update()

    ctf = vtkColorTransferFunction()
    pwf = vtkPiecewiseFunction()
    for i in range(rgba.shape[0]):
        val = CLIM[0] + (CLIM[1] - CLIM[0]) * i / (rgba.shape[0] - 1)
        ctf.AddRGBPoint(val, *rgba[i, :3])
        pwf.AddPoint(val, float(rgba[i, 3]))

    prop = vtkVolumeProperty()
    prop.SetColor(ctf)
    prop.SetScalarOpacity(pwf)
    prop.SetInterpolationTypeToLinear()
    prop.ShadeOff()
    prop.SetScalarOpacityUnitDistance(1.0)

    mapper = vtkSmartVolumeMapper()
    mapper.SetInputConnection(importer.GetOutputPort())
    mapper.SetRequestedRenderModeToRayCast()   # 离屏软件渲染必须强制光线投射
    mapper.AutoAdjustSampleDistancesOff()      # 关闭交互式采样自适应(会欠采样成散点)
    mapper.SetSampleDistance(0.25)             # 细步长, 仿 Amira Voltex 的实心观感

    volume = vtkVolume()
    volume.SetMapper(mapper)
    volume.SetProperty(prop)

    pl = pv.Plotter(off_screen=True, window_size=(DPI_SCALE, DPI_SCALE))
    pl.set_background('black')
    pl.renderer.AddVolume(volume)
    pl.add_bounding_box(color=BOX_COLOR, line_width=2)

    center = np.array(vol.shape[::-1]) / 2.0
    dist = 1.35 * float(np.max(vol.shape))          # 收紧取景, 簇占满画面(仿Amira)
    pl.camera.focal_point = center
    pl.camera.position = center + VIEW_DIR * dist
    pl.camera.up = VIEW_UP
    pl.camera.view_angle = VIEW_ANGLE
    return pl.screenshot(return_img=True)


def main(wells):
    os.makedirs(OUT, exist_ok=True)
    rgba = load_colormap()
    days = [('FXN_20230701', '0701'), ('FXN_20230703', '0703')]
    for well in wells:
        for folder, tag in days:
            vol = load_volume(folder, tag, well)
            if vol.max() == 0:
                print(f'⚠ {well}_{tag}: 空掩膜, 跳过')
                continue
            img = render(crop_and_down(vol), rgba)
            out = os.path.join(OUT, f'{well}_{tag}.png')
            matplotlib.image.imsave(out, img)
            print(f'✅ {well}_{tag}  max={vol.max():.0f} m⁻¹  -> {os.path.relpath(out, ROOT)}')


if __name__ == '__main__':
    import sys
    wells = sys.argv[1:] or ['B9']       # 默认先试 B9 与作者PNG对调
    main(wells)
