# -*- coding: utf-8 -*-
"""图 4 GBAG 模块结构底稿(示意图,纵向信号流;可在 PPT/AI 中精修)。
运行:python src/08_visualization/fig4_gbag.py(在仓库根目录)
输出:paper_figures/fig4_gbag.png / .pdf(600 dpi,单栏 8 cm)
"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.stdout.reconfigure(encoding="utf-8")

C_THIS = "#4477AA"
C_MATH = "#EAF0F8"
C_FIX = "#CC3311"   # "固定"标注用红

plt.rcParams.update({
    "font.family": "Microsoft YaHei",
    "axes.unicode_minus": False,
    "font.size": 6.5,
    "mathtext.fontset": "cm",
})

fig, ax = plt.subplots(figsize=(8 / 2.54, 11.4 / 2.54))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

BOX_X, BOX_W = 4, 76


def mbox(y, h, text, fc="#F7F7F7", ec="#777777", fs=6.0, lw=0.6):
    ax.add_patch(FancyBboxPatch((BOX_X, y), BOX_W, h,
                 boxstyle="round,pad=0.4,rounding_size=1.2",
                 fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(BOX_X + BOX_W / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, zorder=3, linespacing=1.5)


def varrow(y0, y1, x=BOX_X + BOX_W / 2):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>",
                 mutation_scale=8, lw=0.8, color="#333333", zorder=1))


mbox(91, 7, "输入 $F$(dec0 跳连拼接特征,\n最高分辨率解码层)", fc="#EFEFEF", ec="#999999")
varrow(90.6, 87.4)

# 固定 Sobel 三方向(红色强调"固定")
ax.add_patch(FancyBboxPatch((BOX_X, 74), BOX_W, 13, boxstyle="round,pad=0.4,rounding_size=1.2",
             fc="#FDF0EE", ec=C_FIX, lw=0.8, zorder=2))
ax.text(42, 83.5, "固定三维 Sobel 算子 × 3 方向", ha="center", fontsize=6.2,
        fontweight="bold", color=C_FIX, zorder=3)
ax.text(42, 77.8, "$S_w,\\ S_h,\\ S_d$(单轴中心差分 $[-1,0,1]$ $\\otimes$ 另两轴 $[1,2,1]$)\n"
        "buffer,不接收梯度 · 不可学习",
        ha="center", va="center", fontsize=5.6, zorder=3, linespacing=1.5)
varrow(73.6, 70.4)

mbox(60.5, 9.5, "梯度幅值($\\ell_1$ 累加,不压缩弱而真实的边界)\n$G=|S_w\\circledast F|+|S_h\\circledast F|+|S_d\\circledast F|$",
     fc=C_MATH, ec=C_THIS)
varrow(60.1, 56.9)

mbox(47, 9.5, "亮线伪影抑制(批统计 3σ 截断)\n$\\tilde G=\\min(G,\\ \\mu_G+3\\sigma_G)$", fc=C_MATH, ec=C_THIS)
varrow(46.6, 43.4)

# 双门:通道门 + 空间门
ax.add_patch(FancyBboxPatch((BOX_X, 28.5), BOX_W, 14.5, boxstyle="round,pad=0.4,rounding_size=1.2",
             fc=C_MATH, ec=C_THIS, lw=0.8, zorder=2))
ax.text(42, 39.3, "通道门 ⊙ 空间门(门由显式梯度证据驱动)", ha="center",
        fontsize=6.0, fontweight="bold", zorder=3)
ax.text(22, 33.6, "通道门\n$c=\\sigma(\\mathrm{MLP}(\\mathrm{GMP}(\\tilde G)))$",
        ha="center", va="center", fontsize=5.6, zorder=3, linespacing=1.6)
ax.text(62, 33.6, "空间门\n$\\mathcal{S}=\\sigma(W_s(c\\odot\\tilde G))$",
        ha="center", va="center", fontsize=5.6, zorder=3, linespacing=1.6)
ax.plot([42, 42], [30.5, 42], lw=0.5, color="#FFFFFF", zorder=3)
varrow(28.1, 24.9)

# 输出:残差乘性增强 + GN
ax.add_patch(FancyBboxPatch((BOX_X, 15.5), BOX_W, 9, boxstyle="round,pad=0.4,rounding_size=1.2",
             fc="#FFFFFF", ec=C_THIS, lw=0.8, zorder=2))
ax.text(42, 20, "$F_{\\mathrm{out}}=\\mathrm{GN}(F\\odot(1+\\mathcal{S}))$\n"
        "加性 1 保证非边界原样通过",
        ha="center", va="center", fontsize=5.8, zorder=3, linespacing=1.5)
varrow(15.1, 11.9)

mbox(4.5, 7, "输出特征(边界证据自适应放大)", fc="#EFEFEF", ec="#999999")

# 右侧注释
ax.text(97, 66, "$W_s$ 偏置 = −4\n$\\sigma(-4)\\approx 0.018$\n→ 起步近似恒等",
        ha="right", va="center", fontsize=5.2, color="#666666", linespacing=1.6)
ax.text(97, 8, "仅 <0.01 M 参数", ha="right", fontsize=5.4,
        color=C_THIS, fontweight="bold")

fig.tight_layout(pad=0.2)
out = "paper_figures"
os.makedirs(out, exist_ok=True)
fig.savefig(f"{out}/fig4_gbag.png", dpi=600)
fig.savefig(f"{out}/fig4_gbag.pdf")
print("已输出", out, "/fig4_gbag.png|.pdf")
