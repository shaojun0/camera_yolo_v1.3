# _fig_gravity_gate.py 双路重力场检测网络架构草图(PNG, 供按期刊风格重画)。
# 用法: D:/anaconda/envs/camera/python.exe _fig_gravity_gate.py
# 输出: eval_work/fig_gravity_gate.png (300 dpi)

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = r"F:\project\camera_yolo_v1.3\eval_work\fig_gravity_gate.png"

fig, ax = plt.subplots(figsize=(11, 5.6), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 56)
ax.axis("off")

BOX = dict(boxstyle="round,pad=0.35", linewidth=1.1)


def box(x, y, w, h, text, fc, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, mutation_scale=1,
                                boxstyle="round,pad=0.35", linewidth=1.1, facecolor=fc,
                                edgecolor="0.25"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(x1, y1, x2, y2, style="-|>", lw=1.2, color="0.2"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=12, linewidth=lw, color=color))


# 输入
box(1, 20, 13, 12, "输入图像\n(单帧)", "#eef3fb")

# 两条并行路由
box(19, 33, 24, 13, "路一 场景平面拟合路\nMoGe 点图 → 平面拟合\n→ 重力 $g_1$ + 几何质量描述子", "#e8f3e8")
box(19, 6, 24, 13, "路二 透视场先验路\n透视场估计模型\n→ 重力 $g_2$ + 场一致性描述子", "#e8f3e8")

# 门控网络
box(50, 20, 18, 12, "门控网络 (MLP)\n两路描述子 + 夹角\n→ 权重 $w$、可靠度 $r$", "#fdeeee")

# 融合与输出
box(74, 26, 22, 10, "球面加权融合\n$g = \\mathrm{slerp}(g_1, g_2, w)$", "#fff7e0")
box(74, 9, 22, 10, "输出: 重力方向 $g$\n+ 可靠度 $r$ (低可靠→告警)", "#fff7e0")

arrow(14, 28, 18.5, 39)   # 输入 -> 路一
arrow(14, 24, 18.5, 13)   # 输入 -> 路二
arrow(43, 39, 49.5, 30)   # 路一 -> 门控
arrow(43, 13, 49.5, 22)   # 路二 -> 门控
arrow(68, 28, 73.5, 31)   # 门控 -> 融合
arrow(85, 26, 85, 19.5)   # 融合 -> 输出

ax.text(50, 53.5, "二路召回的图像重力场检测网络", ha="center", fontsize=12, weight="bold")
ax.text(31, 47.2, "路一: 有可见地面时直接测量, 高召回, 拟错平面可由描述子识别",
        ha="center", fontsize=8, color="0.35")
ax.text(31, 2.6, "路二: 全场景可用先验, 无偏但保守, 提供独立参照",
        ha="center", fontsize=8, color="0.35")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print(f"图 → {OUT}")
