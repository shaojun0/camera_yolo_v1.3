# _fig_pointcloud_pipeline.py — 论文 1.1 节"氧气瓶点云生成与分割质量门禁"流水线图(图 2)。
# 用法: D:/anaconda/envs/camera/python.exe _fig_pointcloud_pipeline.py
# 输出: eval_work/fig_pointcloud_pipeline.png (300 dpi)

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = r"F:\project\camera_yolo_v1.3\eval_work\fig_pointcloud_pipeline.png"

fig, ax = plt.subplots(figsize=(11, 3.4), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 34)
ax.axis("off")


def box(x, y, w, h, text, fc, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, mutation_scale=1,
                                boxstyle="round,pad=0.35", linewidth=1.1, facecolor=fc,
                                edgecolor="0.25"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=12, linewidth=1.2, color="0.2"))


box(1, 11, 12, 10, "输入图像\n(单帧)", "#eef3fb")
box(17, 18, 19, 10, "旋转框检测 (OBB)\n目标定位与几何提示", "#eef3fb")
box(17, 3, 19, 10, "MoGe 单目点图\n逐像素点云 + 有效掩码", "#e8f3e8")
box(40, 18, 21, 10, "SAM3 实例分割\n框提示 → 批量掩码", "#e8f3e8")
box(40, 3, 21, 10, "掩码裁剪 + 深度带过滤\n去除背景与离群点", "#fff7e0")
box(65, 3, 15, 10, "分割质量门禁\n泄漏比/覆盖率/轴向", "#fdeeee")
box(84, 3, 14, 10, "瓶身点云\n(送 1.3 节判定)", "#e8f3e8")

arrow(13, 16, 16.5, 22)
arrow(13, 16, 16.5, 9)
arrow(36, 23, 39.5, 23)
arrow(36, 8, 39.5, 8)
arrow(50.5, 18, 50.5, 13.5)
arrow(61, 8, 64.5, 8)
arrow(80, 8, 83.5, 8)

ax.text(50, 31.5, "氧气瓶点云生成与分割质量门禁", ha="center", fontsize=12, weight="bold")
ax.text(50, 0.6, "掩码由检测框提示生成：检测框正确时，干净掩码必然位于框内且与框长轴同向——门禁三道检查即该一致性的可计算表述",
        ha="center", fontsize=7.5, color="0.35")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print(f"图 → {OUT}")
