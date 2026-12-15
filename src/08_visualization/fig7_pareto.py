# -*- coding: utf-8 -*-
"""正文图 5 精度-复杂度帕累托图(数据源:Word 初稿表 1;脚本名沿用 fig7)。
运行:python src/08_visualization/fig7_pareto.py(在仓库根目录)
输出:paper_figures/fig5_pareto.png / .pdf(600 dpi,单栏 8 cm)
"""
import os
import sys

import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")

# ---------- 数据(正文表 1:参数量/M, Dice/%) ----------
METHODS = [
    # (名称, 参数量M, Dice, 家族)
    ("ParaSAM2UNet", 240.00, 78.80, "2D-SAM"),
    ("nnSAM",        133.82, 83.23, "2D-SAM"),
    ("2D nnU-Net-ResEnc L", 71.81, 87.54, "2D-CNN"),
    ("U-Net",         37.53, 74.28, "3D-CNN"),
    ("STU-Net",       58.26, 73.77, "3D-CNN"),
    ("nnU-Net-Plain", 44.81, 88.59, "3D-CNN"),
    ("nnU-Net-ResEnc L", 102.40, 88.91, "3D-CNN"),
    ("MedNeXt",       10.96, 87.90, "3D-CNN"),
    ("UNETR",         92.78, 78.56, "3D-Trans"),
    ("nnFormer",     150.00, 76.65, "3D-Trans"),
    ("SwinUNETR",     62.19, 80.59, "3D-Trans"),
    ("CBS-Net(本文)", 13.37, 89.10, "CBS-Net"),
]

# 家族样式:Paul Tol bright(CVD 安全);marker 与颜色双重编码
STYLE = {
    "2D-SAM":    dict(color="#228833", marker="^", label="2D SAM 系"),
    "2D-CNN":    dict(color="#AA3377", marker="D", label="2D CNN"),
    "3D-CNN":    dict(color="#4477AA", marker="o", label="3D CNN"),
    "3D-Trans":  dict(color="#EE3377", marker="s", label="3D Transformer"),
    "CBS-Net":   dict(color="#000000", marker="*", label="CBS-Net(本文)"),
}
# 标签偏移:(log10 x 因子, y 偏移/百分点, 水平对齐)
LABEL_OFF = {
    "ParaSAM2UNet":        (0.00,  0.55, "center"),
    "nnSAM":               (0.07, -0.45, "left"),
    "2D nnU-Net-ResEnc L": (0.06,  0.35, "left"),
    "U-Net":               (0.10, -0.85, "left"),
    "STU-Net":             (-0.09, -0.95, "right"),
    "nnU-Net-Plain":       (0.00, -1.45, "center"),
    "nnU-Net-ResEnc L":    (0.06,  0.35, "left"),
    "MedNeXt":             (0.00, -1.55, "center"),
    "UNETR":               (-0.09, -1.05, "right"),
    "nnFormer":            (-0.09, -0.65, "right"),
    "SwinUNETR":           (0.08,  0.25, "left"),
    "CBS-Net(本文)":       (0.00,  0.60, "center"),
}

plt.rcParams.update({
    "font.family": "Microsoft YaHei",
    "axes.unicode_minus": False,
    "font.size": 6.5,
    "axes.linewidth": 0.6,
})

fig, ax = plt.subplots(figsize=(8 / 2.54, 7.6 / 2.54))  # 单栏 8 cm

# 帕累托前沿(非支配点:MedNeXt → CBS-Net),阶梯虚线
ax.step([10.96, 13.37, 20.7], [87.90, 89.10, 89.10],
        where="post", color="#BBBBBB", lw=0.7, ls=(0, (3, 2)), zorder=1)

for name, params, dice, fam in METHODS:
    st = STYLE[fam]
    if fam == "CBS-Net":
        ax.scatter(params, dice, s=90, color=st["color"], marker="*",
                   zorder=5, edgecolors="white", linewidths=0.4)
    else:
        ax.scatter(params, dice, s=16, color=st["color"], marker=st["marker"],
                   zorder=4, edgecolors="white", linewidths=0.3)
    dlog, dy, ha = LABEL_OFF[name]
    ax.text(params * 10 ** dlog, dice + dy, name, fontsize=5.6, ha=ha,
            va="bottom" if dy > 0 else "top",
            color="#000000" if fam == "CBS-Net" else "#444444",
            fontweight="bold" if fam == "CBS-Net" else "normal", zorder=6)

# CBS-Net 数值注释(细线引出,避开星标上方标签)
ax.annotate("13.37 M, 89.10%", xy=(13.9, 89.35), xytext=(34, 90.7),
            fontsize=5.6, ha="center", color="#000000",
            arrowprops=dict(arrowstyle="-", lw=0.5, color="#888888"))

ax.set_xscale("log")
ax.set_xlim(8, 400)
ax.set_ylim(71.5, 92)
ax.set_xlabel("参数量/M(对数刻度)", fontsize=7)
ax.set_ylabel("Dice 系数/%", fontsize=7)
ax.tick_params(labelsize=6, width=0.6, length=2.5)
ax.grid(True, which="major", lw=0.35, color="#E5E5E5", zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

handles = [plt.Line2D([], [], ls="", marker=STYLE[f]["marker"], ms=4.5,
                      mfc=STYLE[f]["color"], mec="white", mew=0.3,
                      label=STYLE[f]["label"])
           for f in ("2D-SAM", "2D-CNN", "3D-CNN", "3D-Trans", "CBS-Net")]
ax.legend(handles=handles, fontsize=5.6, frameon=False, loc="lower right",
          ncol=1, columnspacing=0.8, handletextpad=0.3, borderaxespad=0.3,
          labelspacing=0.3)

fig.tight_layout(pad=0.4)
out = "paper_figures"
os.makedirs(out, exist_ok=True)
fig.savefig(f"{out}/fig5_pareto.png", dpi=600)
fig.savefig(f"{out}/fig5_pareto.pdf")
print("已输出", out, "/fig5_pareto.png|.pdf")
