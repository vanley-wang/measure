# -*- coding: utf-8 -*-
# ============================================================
# 论文配图: ΔF(Relative Growth Score) vs ATP 散点+回归拟合
#   仿参考论文 图4-6/图4-8 期刊风格:
#   (A) 散点(按药物组着色) + 黑色虚线线性拟合 + 95%置信带 + Pearson框
#   (B) 分组柱状图: ATP相对活力(左轴) + Relative Growth Score(右轴, SEM误差棒)
# 数据: export_delta_scores.py 的输出 (每孔得分 sheet)
# 分组: 表3-1 (阿可拉定24孔) / 表4-5 (联合用药36孔)
# 说明: PCA的F符号任意, 这里统一翻转为"越大=生长越好"(与ATP正相关)
# ============================================================
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DPI = 600

plt.rcParams.update({
    'font.family': 'Times New Roman',
    'mathtext.fontset': 'stix',
    'axes.unicode_minus': False,
    'axes.linewidth': 1.0,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
})


def load_scores(path):
    df = pd.read_excel(path, sheet_name='每孔得分')
    df['Well_ID'] = df['Well_ID'].astype(str).str.upper()
    return df[['Well_ID', 'ATP', 'F得分']].rename(columns={'F得分': 'F'})


def fit_band(x, y):
    """OLS 拟合线 + 95% 置信带"""
    n = len(x)
    b, a = np.polyfit(x, y, 1)
    yhat = a + b * x
    res = y - yhat
    s = np.sqrt(res @ res / (n - 2))
    Sxx = np.sum((x - x.mean()) ** 2)
    t = stats.t.ppf(0.975, n - 2)
    xs = np.linspace(x.min(), x.max(), 200)
    half = t * s * np.sqrt(1.0 / n + (xs - x.mean()) ** 2 / Sxx)
    return xs, a + b * xs, a + b * xs - half, a + b * xs + half


def panel_scatter(ax, x, y, group_order, group_col, colors, r, p, band_color):
    xs, yh, lo, hi = fit_band(x, y)
    ax.fill_between(xs, lo, hi, color=band_color, alpha=0.18, lw=0, zorder=1)
    ax.plot(xs, yh, 'k--', lw=1.6, zorder=3)
    for g, c in zip(group_order, colors):
        m = (group_col == g).values
        ax.scatter(x[m], y[m], s=52, c=c, edgecolors='white', linewidths=0.6,
                   zorder=4, clip_on=False)
    ptxt = 'P < 0.001' if p < 0.001 else ('P = %.3f' % p)
    ax.text(0.045, 0.94, f'Pearson r = {r:.3f}\n{ptxt}', transform=ax.transAxes,
            fontsize=11.5, va='top', ha='left',
            bbox=dict(boxstyle='round,pad=0.45', fc='white', ec='0.35', lw=0.9))


def panel_bars(ax, df, groups, group_names, ctrl):
    """ATP相对活力%(左轴) + Relative Growth Score(右轴), SEM误差棒.
    两轴零刻度严格对齐同一高度, 全宽零刻度虚线; 低饱和度配色."""
    C_ATP, C_RGS, C_EDGE = '#7F9DBA', '#A5C0A0', '0.25'
    g_atp, g_rgs, e_atp, e_rgs = [], [], [], []
    for g in groups:
        sub = df[df['Group'] == g]
        g_atp.append(sub['ATP'].mean()); e_atp.append(sub['ATP'].sem())
        g_rgs.append(sub['Score'].mean()); e_rgs.append(sub['Score'].sem())
    ctrl_atp = df[df['Group'] == ctrl]['ATP'].mean()
    via = np.array(g_atp) / ctrl_atp * 100
    evia = np.array(e_atp) / ctrl_atp * 100
    g_rgs, e_rgs = np.array(g_rgs), np.array(e_rgs)
    xpos = np.arange(len(groups))
    b1 = ax.bar(xpos - 0.18, via, 0.34, color=C_ATP, edgecolor=C_EDGE,
                lw=0.6, yerr=evia, error_kw=dict(capsize=2.5, lw=0.9,
                                                 ecolor='0.2'), zorder=3)
    ax2 = ax.twinx()
    b2 = ax2.bar(xpos + 0.18, g_rgs, 0.34, color=C_RGS, edgecolor=C_EDGE,
                 lw=0.6, yerr=e_rgs, error_kw=dict(capsize=2.5, lw=0.9,
                                                   ecolor='0.2'), zorder=3)
    ax.set_xticks(xpos); ax.set_xticklabels(group_names, fontsize=10.5)
    ax.set_ylabel('Relative Viability (%)', fontsize=11.5, color='#3F4E63')
    ax2.set_ylabel('Relative Growth Score', fontsize=11.5, color='#6E8B5E')
    ax.tick_params(axis='y', colors='#3F4E63')
    ax2.tick_params(axis='y', colors='#6E8B5E')

    # --- 零刻度对齐: 两轴0点置于同一相对高度 ---
    lo_l = min(0.0, float((via - evia).min())) * 1.15
    hi_l = float((via + evia).max()) * 1.18
    f_l = -lo_l / (hi_l - lo_l)                      # 左轴0点相对高度
    lo_r = min(0.0, float((g_rgs - e_rgs).min())) * 1.15
    hi_r = max(0.05, float((g_rgs + e_rgs).max())) * 1.18
    f_r = -lo_r / (hi_r - lo_r)
    if f_l > f_r:   # 右轴0点偏低 → 下移右轴下限
        lo_r = -f_l * hi_r / (1 - f_l)
    else:           # 左轴0点偏低 → 下移左轴下限
        lo_l = -f_r * hi_l / (1 - f_r)
    ax.set_ylim(lo_l, hi_l); ax2.set_ylim(lo_r, hi_r)
    ax.axhline(0, color='0.15', lw=0.9, ls=(0, (4, 3)), zorder=5)

    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=C_ATP, ec=C_EDGE),
               plt.Rectangle((0, 0), 1, 1, fc=C_RGS, ec=C_EDGE)]
    ax.legend(handles, ['ATP Relative Viability (%)', 'Relative Growth Score'],
              fontsize=9.5, frameon=False, loc='upper right')
    for sp in ('top',):
        ax.spines[sp].set_visible(False); ax2.spines[sp].set_visible(False)


def make_figure(df, groups, colors, group_names, ctrl, title, out_png,
                x_label='Relative Growth Score'):
    # 翻转F符号使"越大=生长越好", 并按对照组均值归一 (NC≈1, 仿图4-8)
    r_all, p_all = stats.pearsonr(df['F'], df['ATP'])
    df = df.copy()
    df['Score'] = df['F'] * np.sign(r_all)
    ctrl_mean = df[df['Group'] == ctrl]['Score'].mean()
    df['Score'] = df['Score'] / ctrl_mean
    df['ATP'] = df['ATP'].astype(float)

    dfp = df[df['Group'].isin(groups)]
    x = dfp['Score'].values; y = (dfp['ATP'] / 1e7).values
    r, p = stats.pearsonr(x, y)
    rho = stats.spearmanr(x, y)[0]
    print(f'{title}: n={len(x)}, r={r:+.4f} (p={p:.2e}), rho={rho:+.4f}')
    for g in groups:
        sub = dfp[dfp['Group'] == g]
        print(f'   {g:<10s} n={len(sub):2d}  Score={sub["Score"].mean():+.3f}  '
              f'ATP={sub["ATP"].mean()/1e7:.2f}e7')

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    ax = axes[0]
    panel_scatter(ax, x, y, groups, dfp['Group'], colors, r, p,
                  band_color='0.6')
    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel(r'ATP Level ($\times 10^{7}$ RLU)', fontsize=12)
    ax.tick_params(labelsize=10.5)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    leg = [plt.Line2D([0], [0], marker='o', ls='', markerfacecolor=c,
                      markeredgecolor='white', markersize=8, label=n)
           for c, n in zip(colors, group_names)]
    ax.legend(handles=leg, fontsize=9.5, frameon=True, edgecolor='0.4',
              framealpha=0.95, loc='lower right', handletextpad=0.15,
              borderpad=0.5, labelspacing=0.35)
    panel_bars(axes[1], dfp, groups, group_names, ctrl)
    fig.tight_layout(w_pad=2.6)
    fig.savefig(out_png, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'   saved: {out_png}')


# ================================================================
# 图1: 阿可拉定梯度浓度 (执行手册1.2分组, 全32孔, 仿图4-6/4-8风格)
# ================================================================
FXN_GROUPS = ['Control (N/C)', '20 μM', '40 μM', '80 μM']
FXN_WELLS = {
    'Control (N/C)': ['E11', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F9',
                      'F10', 'F11', 'B11', 'C11', 'D11'],
    '20 μM': ['B2', 'B3', 'B4', 'C2', 'C3', 'C4'],
    '40 μM': ['B5', 'B6', 'B7', 'C5', 'C6', 'C7'],
    '80 μM': ['B8', 'B9', 'B10', 'C8', 'C9', 'C10'],
}
FXN_COLORS = ['#41586E', '#5F8A99', '#83A98F', '#B5C49A']  # 低饱和: 藏蓝→青灰→灰绿→沙绿

fxn = load_scores(os.path.join(HERE, 'output_mednext2',
                               'MedNext_FXN2023_每孔得分_修正配方搜索最优.xlsx'))
fxn['Group'] = [next((g for g, ws in FXN_WELLS.items() if w in ws), None)
                for w in fxn['Well_ID']]
make_figure(fxn, FXN_GROUPS, FXN_COLORS,
            ['Control (N/C)', '20 μM', '40 μM', '80 μM'], 'Control (N/C)',
            'Icaritin (执行手册分组, 32孔)',
            os.path.join(HERE, 'output_mednext2', 'fig_icaritin_deltaF_vs_ATP.png'))

# ================================================================
# 图2: 联合用药 (表4-5, 36孔, 仿图4-8)
# ================================================================
GC_GROUPS = ['NC', '5-FU', 'Gem+5FU', 'Gem+Cis', 'Gem+Ox', '5FU+Ox']
GC_WELLS = {
    'NC': ['F7', 'F8', 'F9', 'F10', 'F11', 'F12'],
    '5-FU': ['C1', 'C2', 'C3', 'C4', 'C5', 'C6'],
    'Gem+5FU': ['C7', 'C8', 'C9', 'C10', 'C11', 'C12'],
    'Gem+Cis': ['D1', 'D2', 'D3', 'D4', 'D5', 'D6'],
    'Gem+Ox': ['E1', 'E2', 'E3', 'E4', 'E5', 'E6'],
    '5FU+Ox': ['F1', 'F2', 'F3', 'F4', 'F5', 'F6'],
}
GC_COLORS = ['#3F5062', '#5E7F9C', '#7FA6A4', '#93B896', '#B3C69B', '#D0CFA0']  # 低饱和六色

gc = load_scores(os.path.join(HERE, 'output_gc032',
                              'GC032_每孔得分_修正配方搜索最优.xlsx'))
gc['Group'] = [next((g for g, ws in GC_WELLS.items() if w in ws), None)
               for w in gc['Well_ID']]
unmapped = gc[gc['Group'].isna()]['Well_ID'].tolist()
if unmapped:
    print('警告: 未分组孔(不进图):', unmapped)
make_figure(gc, GC_GROUPS, GC_COLORS,
            ['NC', '5-FU', 'Gem\n+5FU', 'Gem\n+Cis', 'Gem\n+Ox', '5FU\n+Ox'],
            'NC', '联合用药 (表4-5)',
            os.path.join(HERE, 'output_gc032', 'fig_gc032_deltaF_vs_ATP.png'))

print('[Done]')
