# -*- coding: utf-8 -*-
# 把 ICC scatt_mat + seg_fill 生成作者式 scatt_amira 工程(360° 交互查看 OAC)
#   输出: Data/FXN_2023_new（ICC）/scatt_amira/{well}.hx
#         Data/FXN_2023_new（ICC）/scatt_amira/{well}-files/{well}_{tag}.tif.am
# 依据(此前对 B9_0703 已逐体素验证 corr=1.000000):
#   1. {well}_{tag}.tif.am = (scatt_mat['data_scatt'] × (fill>0)).transpose(0,2,1)
#      float32, 头部到 '# Data section follows\n@1\n'(7615 字节) + 原始 C-order 字节
#      + 末尾 1 个 \n
#   2. Volume Edit 是直通(.modif 与 .tif.am 逐字节相同), 新孔走 Attenuation
#      coef.hx 里 C3/B6 的直连模式: tif.am → Volren, 不生成 .modif
#   3. Volren 的 setLocalMinMax 各孔不同(4000-6500), 但 activateLocalRange+
#      setAutoAdjustRangeMode 1 下并非实际生效窗口, 统一用 4500 即可
#   4. 已有孔(B2,B6,B7,B9,C3,C8,F8,F9)的作者原文件一律不动
import os
import shutil
import sys

import numpy as np
import scipy.io as sio

BASE_ICC = os.path.join('Data', 'FXN_2023_new（ICC）')
OUT_DIR = os.path.join(BASE_ICC, 'scatt_amira')
TAGS = ['0701', '0703']
HDR_MARKER = b'# Data section follows\n@1\n'
TPL_HDR_SRC = os.path.join(OUT_DIR, 'Attenuation coef-files', 'B9_0703.tif.am')
DATA_BYTES = 800 * 800 * 512 * 4


def load_tpl():
    """读取模板 hx 与 tif.am 头部"""
    hx = open(os.path.join(OUT_DIR, 'Attenuation coef.hx'),
              encoding='utf-8', errors='ignore').read().splitlines()
    raw = open(TPL_HDR_SRC, 'rb').read(20000)
    i = raw.find(HDR_MARKER)
    assert i > 0
    return hx, raw[:i + len(HDR_MARKER)]


def split_blocks(hx):
    """从模板 hx 切出: 前导(含 colormap) / 数据加载块 / Volren 块 / 相机块"""
    def find(pred):
        return [i for i, l in enumerate(hx) if pred(l)]
    # 前导: 开头到 physics.icol.am 块结束(第一个 setViewerMask 行)
    pre_end = find(lambda l: l.startswith('"physics.icol.am" setViewerMask'))[0]
    pre = hx[:pre_end + 1]
    # 加载块: [ load ... C3_0701.tif.am ] 到其后第一个 setViewerMask
    a = find(lambda l: '[ load -unit nm' in l and 'C3_0701.tif.am' in l)[0]
    b = find(lambda l: l.startswith('"C3_0701.tif.am" setViewerMask'))[0]
    load_blk = hx[a:b + 1]
    # Volren 块: create HxVolren "Volren" 到其 setPickable
    c = find(lambda l: l == 'create HxVolren "Volren"')[0]
    d = find(lambda l: l == '"Volren" setPickable 1')[0]
    volren_blk = hx[c:d + 1]
    # 相机块: 第一个 viewer 0 setCameraOrientation 到 viewer 1 redraw
    e = find(lambda l: l.startswith('viewer 0 setCameraOrientation'))[0]
    f = find(lambda l: l == 'viewer 1 redraw')[0]
    cam_blk = hx[e:f + 1]
    return pre, load_blk, volren_blk, cam_blk


def build_am(well, tag, hdr_tpl):
    """从 scatt_mat + seg_fill 生成 tif.am"""
    scatt = np.squeeze(sio.loadmat(os.path.join(
        BASE_ICC, f'FXN_2023{tag}', 'scatt_mat',
        f'{well}_{tag}_scatt.mat'))['data_scatt']).astype(np.float32)
    fill = np.squeeze(sio.loadmat(os.path.join(
        BASE_ICC, f'FXN_2023{tag}', 'seg_fill',
        f'{well}_{tag}_fill.mat'))['Data_fill'])
    assert scatt.shape == fill.shape == (512, 800, 800), f'{well}_{tag} 形状异常'
    vol = (scatt * (fill > 0)).astype(np.float32).transpose(0, 2, 1)
    del scatt, fill

    hdr = hdr_tpl.replace(b'B9_0703', f'{well}_{tag}'.encode())
    p = os.path.join(OUT_DIR, f'{well}-files', f'{well}_{tag}.tif.am')
    with open(p, 'wb') as f:
        f.write(hdr)
        f.write(np.ascontiguousarray(vol).tobytes(order='C'))
        f.write(b'\n')
    return p


def build_hx(well, pre, load_blk, volren_blk, cam_blk):
    lines = ['remove -all']
    lines += [l.replace('Attenuation coef-files', f'{well}-files') for l in pre
              if not l.startswith('remove')]
    for n, tag in enumerate(TAGS, 1):
        name = f'{well}_{tag}'
        blk = [l.replace('Attenuation coef-files', f'{well}-files')
               .replace('C3_0701', name) for l in load_blk]
        lines += [''] + ['set hideNewModules 0'] + blk
        vr = [l.replace('C3_0701', name) for l in volren_blk]
        if n > 1:
            vr = [l.replace('"Volren"', f'"Volren({n})"') for l in vr]
        lines += [''] + ['set hideNewModules 0'] + vr
    lines += [''] + cam_blk + ['']
    p = os.path.join(OUT_DIR, f'{well}.hx')
    open(p, 'w', encoding='utf-8').write('\n'.join(lines))
    return p


def main():
    wells = sys.argv[1:]
    if not wells:
        have = {f.split('_')[0] for f in os.listdir(OUT_DIR)
                if f.endswith('.tif.am')}
        for tag in TAGS:  # 以 scatt_mat 全集为准
            d = os.listdir(os.path.join(BASE_ICC, f'FXN_2023{tag}', 'scatt_mat'))
            wells = [w for w in sorted(f.split('_')[0] for f in d
                                       if f.endswith('_scatt.mat'))
                     if w not in have]
        wells = sorted(set(wells))
    print('待处理孔:', wells)

    hx_tpl, hdr_tpl = load_tpl()
    pre, load_blk, volren_blk, cam_blk = split_blocks(hx_tpl)
    for well in wells:
        fdir = os.path.join(OUT_DIR, f'{well}-files')
        os.makedirs(fdir, exist_ok=True)
        cm = os.path.join(OUT_DIR, 'Attenuation coef-files', 'physics.icol.am')
        dst = os.path.join(fdir, 'physics.icol.am')
        if not os.path.exists(dst):
            shutil.copyfile(cm, dst)
        for tag in TAGS:
            p = build_am(well, tag, hdr_tpl)
            print(f'  {well}_{tag}: %.1f MB' % (os.path.getsize(p) / 2**20))
        print('✅', build_hx(well, pre, load_blk, volren_blk, cam_blk))


if __name__ == '__main__':
    main()
