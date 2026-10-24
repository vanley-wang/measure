# -*- coding: utf-8 -*-
# ============================================================
# 各孔 OAC(散射系数 μs)分布图 — 复刻论文图3-4风格,扩展到全部32孔
#   数据: Data/FXN_2023_new（ICC）/{FXN_20230701,0703}/
#         scatt_mat(μs, m⁻¹) + seg_label(Data_label)
#   处理: 掩膜内沿深度轴(axis=0)投影 → mm⁻¹ → jet 伪彩
#         max-MIP(默认, 论文同款暖色壳层观感) / mean(内部致密度, 偏冷)
#         环境变量 OAC_PROJ=mean 可切换
#   色标: 全程固定 0–6 mm⁻¹(论文草稿口径),各孔/两天可直接比较
#   比例尺: 侧向 1 μm/px(measure_excel LongAxis 反推,5/5 精确命中)
#   输出: reports/oac_fig/{mode}/{well}_{group}.png (Day3 | Day5 + 共享色标)
# ============================================================
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import loadmat

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, 'Data', 'FXN_2023_new（ICC）')
OUT = os.path.join(ROOT, 'reports', 'oac_fig')
DPI = 300

VMIN, VMAX = 0.0, 6.0          # mm⁻¹
SCALE_UM = 500                 # 比例尺 500 μm = 500 px(侧向 1 μm/px)

GROUPS = {
    'Control': ['E11', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9', 'F10',
                'F11', 'B11', 'C11', 'D11'],
    '20 μM': ['B2', 'B3', 'B4', 'C2', 'C3', 'C4'],
    '40 μM': ['B5', 'B6', 'B7', 'C5', 'C6', 'C7'],
    '80 μM': ['B8', 'B9', 'B10', 'C8', 'C9', 'C10'],
}
WELL2GRP = {w: g for g, ws in GROUPS.items() for w in ws}
DAYS = {'Day 3': ('FXN_20230701', '0701'), 'Day 5': ('FXN_20230703', '0703')}


def load_var(path, varname):
    m = loadmat(path)
    return np.squeeze(m[varname])


def masked_mean_proj(scatt, label):
    """掩膜内沿 axis=0(深度)均值投影, 返回 mm⁻¹ 的 2D 图, 掩膜外 NaN"""
    m = label > 0
    sums = (scatt * m).sum(axis=0, dtype=np.float64)
    counts = m.sum(axis=0)
    proj = np.divide(sums, counts, out=np.full(counts.shape, np.nan), where=counts > 0)
    return proj / 1000.0  # m⁻¹ → mm⁻¹


def masked_max_proj(scatt, label):
    """掩膜内沿 axis=0 最大密度投影(论文同款观感: 表面壳层高μs主导暖色)"""
    m = label > 0
    proj = np.where(m, scatt, 0).max(axis=0).astype(np.float64)
    proj[m.sum(axis=0) == 0] = np.nan
    return proj / 1000.0


def render(ax, img, title):
    cmap = plt.get_cmap('jet').copy()
    cmap.set_bad('black')
    im = ax.imshow(img, cmap=cmap, vmin=VMIN, vmax=VMAX, interpolation='nearest')
    ax.set_title(title, fontsize=11, pad=4)
    ax.set_xticks([]); ax.set_yticks([])
    # 500 μm 比例尺(白色, 右下角)
    h, w = img.shape
    x0, x1 = w - 40 - SCALE_UM, w - 40
    y0, y1 = h - 40, h - 32
    ax.plot([x0, x1], [y0, y0], color='white', lw=2, solid_capstyle='butt')
    ax.text((x0 + x1) / 2, y0 - 14, f'{SCALE_UM} μm', color='white',
            fontsize=9, ha='center', va='bottom')
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def main(wells=None, mode='max'):
    proj_fn = masked_max_proj if mode == 'max' else masked_mean_proj
    out_dir = os.path.join(OUT, mode)
    os.makedirs(out_dir, exist_ok=True)
    wells = wells or sorted(WELL2GRP)
    for well in wells:
        grp = WELL2GRP[well]
        imgs, ok = {}, True
        for day, (folder, tag) in DAYS.items():
            scatt_p = os.path.join(DATA, folder, 'scatt_mat', f'{well}_{tag}_scatt.mat')
            label_p = os.path.join(DATA, folder, 'seg_label', f'{well}_{tag}_label.mat')
            if not (os.path.exists(scatt_p) and os.path.exists(label_p)):
                print(f'⚠ 缺文件, 跳过 {well} {day}')
                ok = False
                break
            scatt = load_var(scatt_p, 'data_scatt')
            label = load_var(label_p, 'Data_label')
            imgs[day] = proj_fn(scatt, label)
            del scatt, label
        if not ok:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.9))
        for ax, day in zip(axes, ['Day 3', 'Day 5']):
            im = render(ax, imgs[day], f'{day}  ({grp})')
        cbar = fig.colorbar(im, ax=axes, fraction=0.046, pad=0.03)
        cbar.set_label(r'$\mu_s$  (mm$^{-1}$)', fontsize=11)
        fig.savefig(os.path.join(out_dir, f'{well}_{grp.replace(" ", "")}.png'),
                    dpi=DPI, bbox_inches='tight')
        plt.close(fig)
        m3 = np.nanmean(imgs['Day 3']); m5 = np.nanmean(imgs['Day 5'])
        print(f'✅ {well} ({grp})  掩膜内均值 Day3={m3:.2f} → Day5={m5:.2f} mm⁻¹ '
              f'({(m5 - m3) / m3 * 100:+.1f}%)')
    print(f'\n输出目录: {os.path.relpath(out_dir, ROOT)}')


if __name__ == '__main__':
    import sys
    args = sys.argv[1:]
    mode = os.environ.get('OAC_PROJ', 'max')
    if args and args[0] in ('mean', 'max'):
        mode = args.pop(0)
    main(args or None, mode=mode)  # 用法: python oac_dist_figures.py [mean|max] [孔号...]
