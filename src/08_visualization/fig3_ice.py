# -*- coding: utf-8 -*-
"""图 3 ICE 模块结构底稿(示意图,纵向信号流 + 干涉波形小图;可在 PPT/AI 中精修)。
运行:python src/08_visualization/fig3_ice.py(在仓库根目录)
输出:paper_figures/fig3_ice.png / .pdf(600 dpi,单栏 8 cm)
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.stdout.reconfigure(encoding="utf-8")

C_THIS = "#4477AA"
C_MATH = "#EAF0F8"

plt.rcParams.update({
    "font.family": "Microsoft YaHei",
    "axes.unicode_minus": False,
    "font.size": 6.5,
    "mathtext.fontset": "cm",
})

fig, ax = plt.subplots(figsize=(8 / 2.54, 12.2 / 2.54))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

BOX_X, BOX_W = 4, 66          # 主干框
RX = 74                        # 右侧波形区


def mbox(y, h, text, fc="#F7F7F7", ec="#777777", fs=6.0, lw=0.6):
    ax.add_patch(FancyBboxPatch((BOX_X, y), BOX_W, h,
                 boxstyle="round,pad=0.4,rounding_size=1.2",
                 fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(BOX_X + BOX_W / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, zorder=3, linespacing=1.5)


def varrow(y0, y1, x=BOX_X + BOX_W / 2):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>",
                 mutation_scale=8, lw=0.8, color="#333333", zorder=1))


# ---------- 主干(自上而下) ----------
mbox(92, 7, "瓶颈特征 $F\\in\\mathbb{R}^{C\\times D\\times H\\times W}$\n(深度卷积 + 组归一化输出)", fc="#EFEFEF", ec="#999999")
varrow(91.6, 88.4)

mbox(79, 9.5, "幅相参数化\n$A=\\mathrm{softplus}(W_a{*}F),\\quad \\Phi=\\pi\\sin(W_p{*}F)$", fc=C_MATH, ec=C_THIS)
varrow(78.6, 75.4)
ax.text(BOX_X + BOX_W / 2, 74.2, "$Z=A\\,\\mathrm{e}^{\\mathrm{i}\\Phi}\\;\\rightarrow\\;(Z_r,\\ Z_i)$",
        ha="center", fontsize=5.8)
varrow(73.4, 70.2)

mbox(60.5, 9.5, "层内复数深度卷积($1\\times k\\times k$, $k$=5)\n$Z'=(W_r+\\mathrm{i}W_i)\\circledast Z$", fc=C_MATH, ec=C_THIS)
varrow(60.1, 56.9)

mbox(47, 9, "相干幅值\n$M=\\sqrt{{Z'_r}^2+{Z'_i}^2+\\epsilon}$", fc=C_MATH, ec=C_THIS)
varrow(46.6, 43.4)

mbox(33.5, 9.5, "SE 通道注意力(可学习温度 $\\tau$)\n$\\sigma(\\mathrm{MLP}(\\mathrm{GAP}(M))\\cdot\\tau)$", fc=C_MATH, ec=C_THIS)
varrow(33.1, 29.9)

# 残差融合
ax.add_patch(FancyBboxPatch((BOX_X, 21.5), BOX_W, 8, boxstyle="round,pad=0.4,rounding_size=1.2",
             fc="#FFFFFF", ec=C_THIS, lw=0.8, zorder=2))
ax.text(BOX_X + 7, 25.5, "$\\oplus$", fontsize=10, ha="center", va="center", zorder=3)
ax.text(BOX_X + 34, 25.5, "$F_{\\mathrm{out}}=F+W_o\\,(M\\odot\\sigma(\\cdot))$\n(1×1×1 卷积 $W_o$)",
        ha="center", va="center", fontsize=5.8, zorder=3, linespacing=1.5)
varrow(21.1, 17.9)

mbox(10.5, 7, "输出特征(残差流保留原特征)", fc="#EFEFEF", ec="#999999")

# 左侧残差跳线:F 直下到 ⊕
ax.add_patch(FancyArrowPatch((BOX_X - 1.5, 95.5), (BOX_X - 1.5, 25.5),
             arrowstyle="-|>", mutation_scale=8, lw=0.8, color="#888888",
             connectionstyle="arc3,rad=0", ls=(0, (3, 1.5))))
ax.text(BOX_X - 2.6, 60, "残差", rotation=90, ha="center", va="center",
        fontsize=5.4, color="#888888")

# 右侧注释(置于波形区空档,避开曲线)
ax.text(99, 83.5, "仅 +2.41 M 参数\n约 +1 GMACs", ha="right", va="center",
        fontsize=5.4, color=C_THIS, fontweight="bold", linespacing=1.5)
ax.text(99, 42, "注意力偏置与 $W_o$ 初始化\n→ 起步近似恒等映射", ha="right", va="center",
        fontsize=5.2, color="#666666", linespacing=1.5)

# ---------- 右侧干涉波形示意 ----------
t = np.linspace(0, 2.6 * np.pi, 160)


def wave(ytop, title, phase, sumcolor):
    ax.text(RX + 13, ytop, title, ha="center", fontsize=5.6,
            fontweight="bold", color="#333333")
    ax.plot(RX + t / (2.6 * np.pi) * 22, ytop - 5 + 2.0 * np.sin(t + phase),
            lw=0.6, color="#999999")
    ax.plot(RX + t / (2.6 * np.pi) * 22, ytop - 5 + 2.0 * np.sin(t),
            lw=0.6, color="#999999")
    ysum = 2.0 * np.sin(t) + 2.0 * np.sin(t + phase)
    ysum = ysum / np.max(np.abs(ysum) + 1e-9) * 3.2
    ax.plot(RX + t / (2.6 * np.pi) * 22, ytop - 13.5 + ysum,
            lw=1.1, color=sumcolor)
    ax.plot([RX, RX + 22], [ytop - 13.5, ytop - 13.5], lw=0.4, color="#CCCCCC")


ax.text(RX + 11, 88, "复数域切片内滤波\n= 光波干涉", ha="center", fontsize=5.8,
        fontweight="bold", color="#333333", linespacing=1.5)
wave(78, "同相 → 相长", 0, C_THIS)          # 相长:增强类器官结构
wave(52, "反相 → 相消", np.pi, "#CC3311")   # 相消:抑制散斑
ax.text(RX + 11, 33, "上:两路分量(灰)\n下:叠加结果(彩)", ha="center",
        fontsize=5.0, color="#888888", linespacing=1.6)
ax.text(RX + 11, 25, "增强一致的\n类器官结构", ha="center", fontsize=5.2, color=C_THIS)
ax.text(RX + 11, 15, "抑制散斑状\n起伏", ha="center", fontsize=5.2, color="#CC3311")

fig.tight_layout(pad=0.2)
out = "paper_figures"
os.makedirs(out, exist_ok=True)
fig.savefig(f"{out}/fig3_ice.png", dpi=600)
fig.savefig(f"{out}/fig3_ice.pdf")
print("已输出", out, "/fig3_ice.png|.pdf")
