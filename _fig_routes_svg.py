# _fig_routes_svg.py — 把 331.jpg 的三张实拍裁剪图内嵌进 融合网络.svg 的三个示意框:
#   单帧输入的图像框 / 路一 ① RANSAC 的平面示意框 / 路二 ① 姿态角的示意框。
# 照片以 base64 JPEG 内嵌(单文件自包含); 箭头与标注用 SVG 矢量图元叠在照片上(放大不糊, 可手动改)。
# 输入(只读): eval_work/融合网络_原稿.svg + route_331_{input,plane,field}_crop.jpg + route_331_geometry.json
# 输出(覆盖): eval_work/融合网络.svg —— 每次都从原稿重新生成, 可重复运行
# 运行(项目根, 任意带 Pillow 的 python): D:/anaconda/envs/camera/python.exe _fig_routes_svg.py

import base64
import html
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

from PIL import ImageFont

sys.stdout.reconfigure(encoding="utf-8")

WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_work")
SRC = os.path.join(WORK, "融合网络_原稿.svg")
DST = os.path.join(WORK, "融合网络.svg")
FONTS = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")

# 示意框定位: 原稿里该框 rect 的唯一属性串 → 照片
BOX = {
    "input": ('width="166" height="112" rx="6" fill="#e2e8f0" stroke="#94a3b8"', "route_331_input_crop.jpg"),
    "plane": ('width="144" height="70" rx="4" fill="#f8fafc" stroke="#e2e8f0"', "route_331_plane_crop.jpg"),
    "field": ('width="144" height="66" rx="4" fill="#faf5ff" stroke="#e9d5ff"', "route_331_field_crop.jpg"),
}
# 字体名 → (字体文件, 字号 px, 字高 px) —— 与原稿 <style> 里的 class 对应
FONT = {
    "math-bold": ("timesbi.ttf", 12, 8.3),
    "math-10": ("timesi.ttf", 10, 6.6),
    "badge": ("msyh.ttc", 9.5, 8.6),
}
HALO_SW = 1.3  # 箭头白描边的加宽量(照片明暗不定, 描边保证可辨)

PLANE_ARROW = (0.52, 0.57, 0.43)  # 路一法向箭头: 起点占框宽/高的比例, 长度占框高的比例
FIELD_ARROW = (0.52, 0.60, 0.45)  # 路二全局重力箭头
FIELD_GRID = (12, 5, 6.0)         # 路二逐像素场箭头: 列数, 行数, 箭头长度
FIELD_DY = 2.0                    # 场箭头行整体下移量(箭头朝上, 不下移则顶行贴框)
FIELD_SW = 0.9                    # 场箭头线宽

# 白描边箭头的 markerWidth 按"描边线宽 = 彩色线宽 + HALO_SW, 头部比彩色头部大一圈"定:
# 粗箭头彩色头部 = 6 × (1.8~2), 描边头部 = 4.2 × (1.8~2 + 1.3); 场箭头彩色头部 = 2.6 × 0.9, 描边头部 = 1.6 × (0.9 + 1.3)
DEFS = """    <clipPath id="clip-input"><rect x="0" y="0" width="166" height="112" rx="6" /></clipPath>
    <clipPath id="clip-plane"><rect x="0" y="0" width="144" height="70" rx="4" /></clipPath>
    <clipPath id="clip-field"><rect x="0" y="0" width="144" height="66" rx="4" /></clipPath>
    <marker id="arrow-purple-s" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="2.6" markerHeight="2.6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#7c3aed" />
    </marker>
    <marker id="arrow-white-l" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#ffffff" />
    </marker>
    <marker id="arrow-white-s" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="1.6" markerHeight="1.6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#ffffff" />
    </marker>
"""


def n(x):
    """紧凑数字。"""
    return f"{x:.2f}".rstrip("0").rstrip(".")


def image(key, w, h, jpg):
    with open(os.path.join(WORK, jpg), "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return (f'<image x="0" y="0" width="{w}" height="{h}" preserveAspectRatio="none" '
            f'clip-path="url(#clip-{key})" xlink:href="data:image/jpeg;base64,{b64}" />')


def label(ind, x, y, text, font, cls, style, plates):
    """压在照片上的文字标注: 先垫一块半透明白底再写字。白底矩形记入 plates(场箭头据此避让)。"""
    fname, px, cap = FONT[font]
    f = ImageFont.truetype(os.path.join(FONTS, fname), round(px * 10))
    w = f.getlength(html.unescape(text)) / 10
    plates.append((x - 2.5, y - cap - 2.5, x + w + 2.5, y + 2))
    attr = f' class="{cls}"' + (f' style="{style}"' if style else "")
    return (f'<rect x="{n(x - 2.5)}" y="{n(y - cap - 2.5)}" width="{n(w + 5)}" height="{n(cap + 4.5)}" rx="2.5" '
            f'fill="#ffffff" fill-opacity="0.8" />{ind}'
            f'<text x="{n(x)}" y="{n(y)}"{attr}>{text}</text>')


def arrow(ind, x1, y1, x2, y2, color, sw, marker):
    """带白描边的箭头: 白色粗线垫底, 彩色线在上。"""
    coords = f'x1="{n(x1)}" y1="{n(y1)}" x2="{n(x2)}" y2="{n(y2)}"'
    return (f'<line {coords} stroke="#ffffff" stroke-width="{n(sw + HALO_SW)}" marker-end="url(#arrow-white-l)" />'
            f'{ind}<line {coords} stroke="{color}" stroke-width="{n(sw)}" marker-end="url(#{marker})" />')


def up2d(g):
    """重力(向上, 相机系 x右 y下 z前)在图像平面上的投影方向。"""
    norm = math.hypot(g[0], g[1])
    return g[0] / norm, g[1] / norm


def input_group(geo):
    w, h, ind = 166, 112, "\n    "
    x1, y1, x2, y2 = geo["crops"]["input"]["box"]
    assert abs((x2 - x1) / (y2 - y1) - w / h) < 1e-3, "输入裁剪框与示意框宽高比不一致"
    y_roi = (geo["roi_top_y"] - y1) / (y2 - y1) * h  # 下部 ROI 上沿换算到框内坐标
    plates = []
    return '<g transform="translate(30, 56)">' + ind + ind.join([
        image("input", w, h, BOX["input"][1]),
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="6" fill="none" stroke="#94a3b8" />',
        f'<rect x="2" y="{n(y_roi)}" width="162" height="{n(110 - y_roi)}" rx="3" fill="#3b82f6" fill-opacity="0.14" '
        f'stroke="#2563eb" stroke-width="1.2" stroke-dasharray="4,2" />',
        label(ind, 8, 104, "下部 45% ROI", "badge", "badge-text", "fill:#1d4ed8; font-weight:bold;", plates),
        label(ind, 8, 15, "I ∈ ℝ^(H×W×3)", "math-bold", "math-bold", "", plates),
    ]) + "\n  </g>"


def plane_group(geo):
    w, h, ind = 144, 70, "\n      "
    ux, uy = up2d(geo["g1"])
    sx, sy = PLANE_ARROW[0] * w, PLANE_ARROW[1] * h
    ex, ey = sx + ux * PLANE_ARROW[2] * h, sy + uy * PLANE_ARROW[2] * h
    plates = []
    return '<g transform="translate(10, 26)">' + ind + ind.join([
        image("plane", w, h, BOX["plane"][1]),
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="4" fill="none" stroke="#e2e8f0" />',
        arrow(ind, sx, sy, ex, ey, "#0d9488", 2, "arrow-teal"),
        label(ind, ex + 4.5, ey + 4, "n", "math-bold", "math-bold", "fill:#0d9488;", plates),
        label(ind, 6, 65, "|(pᵢ - pₐ)·n| &lt; τ", "math-10", "math-text", "font-size:10px; fill:#2563eb;", plates),
    ]) + "\n    </g>"


def field_group(geo):
    w, h, ind = 144, 66, "\n      "
    cols, rows, length = FIELD_GRID
    ux, uy = up2d(geo["g2"])
    sx, sy = FIELD_ARROW[0] * w, FIELD_ARROW[1] * h
    ex, ey = sx + ux * FIELD_ARROW[2] * h, sy + uy * FIELD_ARROW[2] * h
    plates = []
    lab_u = label(ind, 4, 10.5, "U(x,y)", "math-10", "math-text", "font-size:10px; fill:#7c3aed;", plates)
    lab_g = label(ind, ex + 4.5, ey + 4, "g₂", "math-bold", "math-bold", "fill:#dc2626;", plates)
    # 场箭头: 框内均匀布点, 方向取几何文件里最近的采样; 落到标注白底上的不画
    pts = geo["field_arrows"]
    lines = []
    for j in range(rows):
        for i in range(cols):
            x, y = (i + 0.5) * w / cols, (j + 0.5) * h / rows + FIELD_DY
            _, _, dx, dy = min(pts, key=lambda p: (p[0] * w - x) ** 2 + (p[1] * h - y) ** 2)
            if any(px0 - 1 <= x <= px1 + 1 and py0 - 1 <= y <= py1 + 1 for px0, py0, px1, py1 in plates):
                continue
            lines.append(f'<line x1="{n(x)}" y1="{n(y)}" x2="{n(x + dx * length)}" y2="{n(y + dy * length)}" />')
    field = "\n        ".join(lines)
    return '<g transform="translate(10, 26)">' + ind + ind.join([
        image("field", w, h, BOX["field"][1]),
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="4" fill="none" stroke="#e9d5ff" />',
        f'<g stroke="#ffffff" stroke-width="{n(FIELD_SW + HALO_SW)}" marker-end="url(#arrow-white-s)">\n'
        f'        {field}\n      </g>',
        f'<g stroke="#7c3aed" stroke-width="{n(FIELD_SW)}" marker-end="url(#arrow-purple-s)">\n'
        f'        {field}\n      </g>',
        arrow(ind, sx, sy, ex, ey, "#dc2626", 1.8, "arrow-red"),
        lab_u,
        lab_g,
    ]) + "\n    </g>"


def replace_group(svg, rect_sig, new_group):
    """rect_sig 所在的最内层 <g>…</g> 整体替换为 new_group。"""
    assert svg.count(rect_sig) == 1, f"示意框定位不唯一: {rect_sig}"
    i = svg.index(rect_sig)
    g0, g1 = svg.rfind("<g ", 0, i), svg.index("</g>", i) + len("</g>")
    return svg[:g0] + new_group + svg[g1:]


def main():
    with open(os.path.join(WORK, "route_331_geometry.json"), encoding="utf-8") as f:
        geo = json.load(f)
    with open(SRC, encoding="utf-8", newline="") as f:
        svg = f.read()
    nl = "\r\n" if "\r\n" in svg else "\n"

    root_old = '<svg xmlns="http://www.w3.org/2000/svg" viewBox='
    assert svg.startswith("<svg") and svg.count(root_old) == 1, "根元素与预期不符"
    assert svg.count("  </defs>") == 1, "<defs> 定位失败"
    svg = svg.replace(root_old, '<svg xmlns="http://www.w3.org/2000/svg" '
                                'xmlns:xlink="http://www.w3.org/1999/xlink" viewBox=', 1)
    svg = svg.replace("  </defs>", DEFS.replace("\n", nl) + "  </defs>", 1)
    for key, group in (("input", input_group), ("plane", plane_group), ("field", field_group)):
        svg = replace_group(svg, BOX[key][0], group(geo).replace("\n", nl))

    ET.fromstring(svg.encode("utf-8"))  # 必须是合法 XML
    with open(DST, "w", encoding="utf-8", newline="") as f:
        f.write(svg)
    print(f"已写入 {os.path.basename(DST)}({len(svg.encode('utf-8')) / 1024:.0f} KB): "
          f"输入框 / 路一 RANSAC 框 / 路二姿态角框 已换成 331.jpg 实拍图")


if __name__ == "__main__":
    main()
