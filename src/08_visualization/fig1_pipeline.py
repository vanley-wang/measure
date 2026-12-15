# -*- coding: utf-8 -*-
"""图 1 端到端总体流程底稿(示意图,matplotlib 框图;可在 PPT/AI 中精修)。
运行:python src/08_visualization/fig1_pipeline.py(在仓库根目录)
输出:paper_figures/fig1_pipeline.png / .pdf(600 dpi,通栏 17 cm)
"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.stdout.reconfigure(encoding="utf-8")

C_THIS = "#4477AA"      # 本文工作(蓝)
C_REF1 = "#888888"      # 沿用文献[1](灰)
C_BOXF = "#FFFFFF"
C_HEAD = "#EAF0F8"

plt.rcParams.update({
    "font.family": "Microsoft YaHei",
    "axes.unicode_minus": False,
    "font.size": 6.5,
})

fig, ax = plt.subplots(figsize=(17 / 2.54, 6.4 / 2.54))
ax.set_xlim(0, 100)
ax.set_ylim(0, 40)
ax.axis("off")


def stage(x0, w, title, tag, tagcolor):
    box = FancyBboxPatch((x0, 3), w, 33, boxstyle="round,pad=0.3,rounding_size=1",
                         fc=C_BOXF, ec="#333333", lw=0.8, zorder=2)
    ax.add_patch(box)
    head = FancyBboxPatch((x0, 30.5), w, 5.5, boxstyle="round,pad=0.3,rounding_size=1",
                          fc=C_HEAD, ec="none", zorder=3)
    ax.add_patch(head)
    ax.text(x0 + w / 2, 33.2, title, ha="center", va="center",
            fontsize=7, fontweight="bold", zorder=4)
    ax.text(x0 + w - 0.8, 30.2, tag, ha="right", va="top",
            fontsize=5.5, color=tagcolor, fontweight="bold", zorder=4)


def arrow(x0, x1):
    ax.add_patch(FancyArrowPatch((x0, 19.5), (x1, 19.5),
                 arrowstyle="-|>", mutation_scale=9, lw=1.0, color="#333333"))


def subbox(x, y, w, h, text, fc="#F7F7F7", fs=5.8, ec="#AAAAAA"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.6",
                                fc=fc, ec=ec, lw=0.5, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, zorder=4, linespacing=1.35)


# ---------- ① SS-OCT 纵向成像 ----------
stage(1, 21, "① SS-OCT 纵向成像", "沿用文献[1]", C_REF1)
subbox(3, 21.5, 7.5, 6.5, "Day 3\n给药前", fc="#EFEFEF")
subbox(12, 21.5, 7.5, 6.5, "Day 5\n给药 48 h 后", fc="#EFEFEF")
ax.text(11.5, 18.6, "同一孔 · 纵向自身对照 · 1310 nm 无标记\n原始体数据 800×800×1024", ha="center",
        fontsize=5.4, color="#555555", linespacing=1.5)
subbox(3, 8, 16.5, 7.5, "终点 ATP 荧光检测\n(仅 Day 5, 金标准)", fc="#FBF3E6")

# ---------- ② CBS-Net 三维分割 ----------
stage(26, 22, "② CBS-Net 三维分割", "本文", C_THIS)
subbox(28, 21.5, 8, 6.5, "128³ 图块\nz-score 归一化\n高斯抑散斑", fc="#F7F7F7")
subbox(37.5, 21.5, 9, 6.5, "MedNeXt-B\n+ ICE + GBAG\n+ 骨架召回损失", fc="#EAF0F8", ec=C_THIS)
subbox(28, 12.5, 18.5, 6, "75% 重叠滑窗推理 → 全孔分割掩膜\n(全自动,无需 ROI / 交互)", fc="#F7F7F7")
subbox(28, 5.5, 18.5, 5, "Dice 89.10% · 13.37 M 参数", fc="#F7F7F7")

# ---------- ③ 特征提取与表型分层 ----------
stage(52, 22, "③ 特征提取与表型分层", "分层沿用[1] / 掩膜自有", C_REF1)
subbox(54, 21.5, 18, 6.5, "逐类器官:11 维形态参数\n+ OAC 均值/标准差(式 11)", fc="#F7F7F7")
subbox(54, 12.5, 18, 6, "K-means 表型分层(K=6 → 4 表型,\n冻结模型,两队列共用)", fc="#F7F7F7")
for i, (c, lab) in enumerate([("#CC3311", "囊状"), ("#DDAA33", "大实心"),
                              ("#228833", "小实心"), ("#4477AA", "高OAC")]):
    ax.scatter(57 + i * 4.6, 8.6, s=26, color=c, zorder=4, edgecolors="white", linewidths=0.4)
    ax.text(57 + i * 4.6, 6.9, lab, ha="center", fontsize=5.2, color="#555555")
subbox(54, 4.2, 18, 2.2, "逐孔逐簇统计量 → 44 维特征向量", fc="#F7F7F7", fs=5.4)

# ---------- ④ PSD 得分与验证 ----------
stage(78, 21, "④ PSD 得分与验证", "本文", C_THIS)
subbox(80, 21.5, 17, 6.5, "特征级差分 ΔX = X(Day5) − X(Day3)\n(式 12,降维前去除基线)",
       fc="#EAF0F8", ec=C_THIS, fs=5.5)
subbox(80, 12.5, 17, 6, "16 特征 → PCA(K=5, Kaiser 准则)\n→ PSD 综合得分 F(式 13~14)", fc="#EAF0F8", ec=C_THIS)
subbox(80, 4.2, 17, 5.5, "与 ATP 回归验证:\nr = 0.930(32 孔)/ 0.830(36 孔)", fc="#F7F7F7")

for x0, x1 in ((22.4, 25.6), (48.4, 51.6), (74.4, 77.6)):
    arrow(x0, x1)

# ATP 金标准箭头(① 底部 → ④ 底部)
ax.add_patch(FancyArrowPatch((11.5, 7.7), (11.5, 1.5), arrowstyle="-",
             lw=0.6, color="#C08A2D", ls=(0, (2, 1.5))))
ax.add_patch(FancyArrowPatch((11.5, 1.5), (88.5, 1.5), arrowstyle="-",
             lw=0.6, color="#C08A2D", ls=(0, (2, 1.5))))
ax.add_patch(FancyArrowPatch((88.5, 1.5), (88.5, 4.0), arrowstyle="-|>",
             mutation_scale=7, lw=0.6, color="#C08A2D", ls=(0, (2, 1.5))))
ax.text(50, 0.6, "终点 ATP(金标准对照)", ha="center", fontsize=5.4, color="#C08A2D")

fig.tight_layout(pad=0.2)
out = "paper_figures"
os.makedirs(out, exist_ok=True)
fig.savefig(f"{out}/fig1_pipeline.png", dpi=600)
fig.savefig(f"{out}/fig1_pipeline.pdf")
print("已输出", out, "/fig1_pipeline.png|.pdf")
