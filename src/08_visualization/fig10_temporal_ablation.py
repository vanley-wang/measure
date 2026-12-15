# -*- coding: utf-8 -*-
"""正文图 7 时序口径消融柱状图(数据源:Word 初稿表 10 / Table3_temporal_ablation.xlsx;
PSD 列取定版 r=0.930/0.830,Word 稿表 10 中的 0.934/0.880 为誊写错误,见检查报告第六节)。
运行:python src/08_visualization/fig10_temporal_ablation.py(在仓库根目录)
输出:paper_figures/fig7_temporal_ablation.png / .pdf(600 dpi,单栏 8 cm)
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

# ---------- 数据(正文表 10,|r|;静态口径符号在两队列间翻转,图注说明) ----------
FORMULATIONS = ["静态终点 F\n(Day 5)", "ΔF\n(逐日 PCA 基)", "ΔF\n(共享 PCA 基)", "PSD 得分\n(本文,特征级)"]
R_FXN = [0.900, 0.721, 0.071, 0.930]   # 阿可拉定 32 孔(原值 −0.900/−0.721/−0.071/+0.930)
R_GC = [0.861, 0.642, 0.285, 0.830]    # 联合化疗 36 孔
NS = [False, False, True, False]       # 共享基不显著

C_FXN, C_GC = "#4477AA", "#EE7733"     # Tol bright,蓝/橙 CVD 安全对

plt.rcParams.update({
    "font.family": "Microsoft YaHei",
    "axes.unicode_minus": False,
    "font.size": 6.5,
    "axes.linewidth": 0.6,
})

fig, ax = plt.subplots(figsize=(8 / 2.54, 5.8 / 2.54))

x = np.arange(len(FORMULATIONS))
w = 0.36
b1 = ax.bar(x - w / 2, R_FXN, w, color=C_FXN, label="阿可拉定队列(32 孔)",
            edgecolor="white", linewidth=0.5, zorder=3)
b2 = ax.bar(x + w / 2, R_GC, w, color=C_GC, label="联合化疗队列(36 孔)",
            edgecolor="white", linewidth=0.5, zorder=3)

# PSD 组高亮:加黑色描边
for b in list(b1[-1:]) + list(b2[-1:]):
    b.set_edgecolor("#000000")
    b.set_linewidth(0.9)

# 柱顶数值直标(8 根柱全标,论文惯例)
for bars, vals in ((b1, R_FXN), (b2, R_GC)):
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.3f}",
                ha="center", va="bottom", fontsize=5.4, color="#333333")

# 共享基不显著标记(置于该组两柱上方空档,避开 0.285 直标)
for xi, ns in zip(x, NS):
    if ns:
        ax.text(xi, 0.42, "n.s.", ha="center", fontsize=5.6,
                color="#888888", style="italic")

ax.set_xticks(x)
ax.set_xticklabels(FORMULATIONS, fontsize=5.8)
ax.set_ylabel("与终点 ATP 的 |Pearson r|", fontsize=7)
ax.set_ylim(0, 1.18)
ax.tick_params(labelsize=6, width=0.6, length=2.5)
ax.grid(True, axis="y", lw=0.35, color="#E5E5E5", zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(fontsize=5.6, frameon=False, loc="upper right",
          handletextpad=0.3, borderaxespad=0.2)

fig.tight_layout(pad=0.4)
out = "paper_figures"
os.makedirs(out, exist_ok=True)
fig.savefig(f"{out}/fig7_temporal_ablation.png", dpi=600)
fig.savefig(f"{out}/fig7_temporal_ablation.pdf")
print("已输出", out, "/fig7_temporal_ablation.png|.pdf")
