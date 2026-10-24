# -*- coding: utf-8 -*-
# 把 nnUNet cluster_amira 的 Unified_Labels.tif 转成 ICC cluster_amira 同款 Amira 工程
#   输出: Data/FXN_2023_new（ICC）/cluster_amira/{well}.hx
#         Data/FXN_2023_new（ICC）/cluster_amira/{well}-files/{well}_{tag}_Unified_Labels.tif.am
# 依据(已逐体素验证, 见 memory/amira-render-recipe 与会话记录):
#   1. 作者 .am 数据段 = 原始 uint8 C-order 字节 + 末尾 1 个 \n, 头部到
#      '# Data section follows\n@1\n' 为止
#   2. .am 的非零掩膜 == ICC seg_fill 的 fill>0 (原样 loadmat 朝向, 不转置)
#      → 写盘前把 tif 在 fill 之外清零
#   3. Surface View 的 patch setMinMax 0 N, N = 该天非零标签种类数
#      (B9_0701 uniq [0,1,2,3,4] -> 0 4; B9_0703 uniq [0,2,3,4] -> 0 3)
#   4. hx 模板: 先删 selectTriangles 行(二进制串可能含孔名), 再替换孔名
#   5. 三个 colormap 文件跨孔完全相同, 直接从模板孔复制
import os
import shutil
import sys

import numpy as np
import scipy.io as sio
import tifffile

# ================= 1. 配置区 =================
BASE_NNUNET = os.path.join('Data', 'nnUNet_FXN_2023')
BASE_ICC = os.path.join('Data', 'FXN_2023_new（ICC）')
OUT_DIR = os.path.join(BASE_ICC, 'cluster_amira')
TAGS = ['0701', '0703']
TEMPLATE_WELL = 'B9'          # hx / .am 头部模板来源孔
HDR_MARKER = b'# Data section follows\n@1\n'
COLORMAPS = ['My_colormap.am', 'labels.am', 'physics.icol.am']


def find_template_header(tag):
    """取模板孔 .am 的头部文本(含 marker), 供替换孔名后复用"""
    p = os.path.join(OUT_DIR, f'{TEMPLATE_WELL}-files',
                     f'{TEMPLATE_WELL}_{tag}_Unified_Labels.tif.am')
    raw = open(p, 'rb').read()
    idx = raw.find(HDR_MARKER)
    assert idx > 0, f'模板头部 marker 未找到: {p}'
    hdr = raw[:idx + len(HDR_MARKER)]
    assert hdr.count(HDR_MARKER) == 1
    return hdr, idx + len(HDR_MARKER)  # (头部, 数据起始偏移)


def build_am(well, tag, hdr_tpl):
    """从 nnUNet tif 生成 fill 限制后的 .am, 返回 (非零标签种类数 N, 写盘路径)"""
    tif_path = os.path.join(BASE_NNUNET, f'FXN_{tag}', 'cluster_amira',
                            f'{well}_{tag}_Unified_Labels.tif')
    vol = tifffile.imread(tif_path)
    assert vol.dtype == np.uint8 and vol.ndim == 3

    fill = np.squeeze(sio.loadmat(os.path.join(
        BASE_ICC, f'FXN_2023{tag}', 'seg_fill',
        f'{well}_{tag}_fill.mat'))['Data_fill'])
    assert fill.shape == vol.shape, f'{well}_{tag} fill/tif 形状不一致'

    # fill 之外清零 (作者 .am 非零掩膜 == fill>0)
    out = np.where(fill > 0, vol, 0).astype(np.uint8)
    n_label = int(np.unique(out).size - (1 if (out == 0).any() else 0))

    hdr = hdr_tpl.replace(TEMPLATE_WELL.encode(), well.encode())
    am_path = os.path.join(OUT_DIR, f'{well}-files',
                           f'{well}_{tag}_Unified_Labels.tif.am')
    with open(am_path, 'wb') as f:
        f.write(hdr)
        f.write(np.ascontiguousarray(out).tobytes(order='C'))
        f.write(b'\n')  # 作者 .am 数据段末尾固定多 1 个 \n
    return n_label, am_path


def build_hx(well, n_by_tag):
    """从模板孔 hx 生成新孔 hx: 删 selectTriangles 行 -> 替换孔名 -> 逐块替换 patch N"""
    tpl_path = os.path.join(OUT_DIR, f'{TEMPLATE_WELL}.hx')
    lines = open(tpl_path, encoding='utf-8', errors='ignore').read().splitlines()
    lines = [l for l in lines if 'selectTriangles' not in l]  # 必须在替换孔名前删

    # hx 中 0701 的 Surface View 块在前、0703 的 Surface View(2) 在后(模板已验证)
    out, seen = [], 0
    for l in lines:
        if 'patch setMinMax 0' in l:
            name = 'Surface View' if seen == 0 else f'Surface View({seen + 1})'
            tag = TAGS[seen] if seen < len(TAGS) else TAGS[-1]
            l = f'"{name}" patch setMinMax 0 {n_by_tag[tag]}'
            seen += 1
        out.append(l.replace(TEMPLATE_WELL, well))
    hx_path = os.path.join(OUT_DIR, f'{well}.hx')
    open(hx_path, 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    return hx_path


def main():
    wells = sys.argv[1:]
    if not wells:  # 默认: nnUNet tif 全集 - 已有 hx 的孔
        have = {f[:-len('.hx')] for f in os.listdir(OUT_DIR) if f.endswith('.hx')}
        tifs = os.listdir(os.path.join(BASE_NNUNET, f'FXN_{TAGS[0]}', 'cluster_amira'))
        wells = sorted(f[:-len(f'_{TAGS[0]}_Unified_Labels.tif')]
                       for f in tifs if f.endswith(f'_{TAGS[0]}_Unified_Labels.tif'))
        wells = [w for w in wells if w not in have]
    print('待处理孔:', wells)

    hdr_tpls = {tag: find_template_header(tag)[0] for tag in TAGS}
    for well in wells:
        fdir = os.path.join(OUT_DIR, f'{well}-files')
        os.makedirs(fdir, exist_ok=True)
        for cm in COLORMAPS:  # 三个 colormap 跨孔相同, 直接复制
            src = os.path.join(OUT_DIR, f'{TEMPLATE_WELL}-files', cm)
            dst = os.path.join(fdir, cm)
            if not os.path.exists(dst):
                shutil.copyfile(src, dst)
        n_by_tag = {}
        for tag in TAGS:
            n_by_tag[tag], am_path = build_am(well, tag, hdr_tpls[tag])
            print(f'  {well}_{tag}: N={n_by_tag[tag]}  {am_path}')
        hx_path = build_hx(well, n_by_tag)
        print(f'✅ {well}: {hx_path}')


if __name__ == '__main__':
    main()
