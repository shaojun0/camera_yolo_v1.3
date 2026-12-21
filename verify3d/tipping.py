import math

import cv2
import numpy as np


def split_mask_components(mask, min_frac=0.12, min_px=300):
    """mask 粘连防御:按连通域拆分,只保留够大的块(每块视为一个瓶子)。

    两瓶粘连时 SAM3 偶尔会圈进同一个 mask,直接 PCA 会把两根轴混成一根。
    返回 uint8 mask 列表;单连通或全部过小时返回 [原 mask]。
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 2:  # 背景 + 单个连通块
        return [mask]
    area = int(mask.sum())
    comps = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a >= min_px and a >= min_frac * area:
            comps.append((labels == i).astype(np.uint8))
    return comps or [mask]


def mask_long_axis(mask):
    """从分割 mask 估计瓶子长轴方向(2D 单位向量,图像坐标)。

    用 mask 像素坐标的主成分方向,避免 minAreaRect 的角度约定。
    """
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return None
    pts = np.stack((xs, ys), axis=1).astype(np.float64)
    cov = np.cov((pts - pts.mean(axis=0)).T)
    eigval, eigvec = np.linalg.eigh(cov)
    axis = eigvec[:, int(np.argmax(eigval))]
    return axis / np.linalg.norm(axis)


def merge_collinear_segments(pts_list, axis_par_deg=25.0, align_min=0.75):
    """被遮挡隔断的同瓶段合并为整体:各段 PCA 后,轴向近平行且质心连线沿轴的段归为一簇。

    输入/输出均为 (N,3) 点集列表(相机系)。"共线"两条件缺一不可:
    仅平行会把并排双瓶合成一簇(它们的质心连线垂直于轴),仅连线对齐会把交叉杆误并;
    噪声块轴向随机,通常不与瓶身共线,维持独立簇交给伸长比滤波处置。
    并查集聚类,簇合并后重算质心与主轴(以合并后的整体轴继续判后续段)。
    """
    n = len(pts_list)
    if n <= 1:
        return list(pts_list)
    cos_par = math.cos(math.radians(axis_par_deg))

    cents, axes = [], []
    for pts in pts_list:
        c = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        cents.append(c)
        axes.append(vt[0])

    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            ri, rj = find(i), find(j)
            if ri == rj:
                continue
            par = abs(float(axes[ri] @ axes[rj]))
            link = cents[rj] - cents[ri]
            norm = float(np.linalg.norm(link))
            align = abs(float(link @ axes[ri])) / max(norm, 1e-9) if norm > 1e-9 else 1.0
            if par >= cos_par and align >= align_min:
                parent[rj] = ri
                allp = np.vstack([pts_list[k] for k in range(n) if find(k) == ri])
                cents[ri] = allp.mean(axis=0)
                _, _, vt = np.linalg.svd(allp - cents[ri], full_matrices=False)
                axes[ri] = vt[0]

    groups = {}
    for k in range(n):
        groups.setdefault(find(k), []).append(pts_list[k])
    return [np.vstack(g) for g in groups.values()]


def obb_polygon(obb):
    """xywhr(cx,cy,w,h,r 弧度) → (4,2) float 角点,w 沿 r 方向(与 api/routes.py 绘制同约定)。

    不用 cv2.boxPoints:其角度约定是度且为 minAreaRect 语义,与 ultralytics 弧度 xywhr 不一致。
    """
    cx, cy, w, h, r = obb
    c, s = math.cos(r), math.sin(r)
    rot = np.array([[c, -s], [s, c]])
    corners = np.array([[-w/2, -h/2], [w/2, -h/2], [w/2, h/2], [-w/2, h/2]])
    return corners @ rot.T + np.array([cx, cy])


def seg_quality_gate(mask, obb, axis_dev_max=25.0, coverage_min=0.4, leak_max=0.5):
    """遮挡污染门禁:mask 裁剪到 OBB 旋转框内,再查泄漏比/覆盖率/轴向一致性。

    mask: bool/uint8 H×W;obb: xywhr(弧度)。
    返回 (ok, info);info = {mask(裁后bool H×W), coverage, axis_dev, in_obb, reason(仅失败时)}。
    三道检查(任一不过即拒):
    - 泄漏比 in_obb = 裁后面积/原始面积,低于 leak_max 说明 mask 大半在 OBB 框外,
      SAM3 混入了 bbox 内框外的遮挡物(裁剪同时直接去除这些像素);
    - 覆盖率 coverage = 裁后面积/OBB 面积,过低说明瓶身仅局部可见,局部 PCA 不代表整体轴向;
    - 轴向偏差 axis_dev = 裁后 mask 2D 主轴与 OBB 长轴夹角(度)——干净分割必然同向,
      偏离大说明可见段被斜切或框内混入大块斜物(径向躺倒的投影主轴仍与 OBB 同向,不误伤)。
    """
    m = mask.astype(bool)
    poly_mask = np.zeros(m.shape, np.uint8)
    cv2.fillPoly(poly_mask, [obb_polygon(obb).astype(np.int32)], 1)
    poly_area = int(poly_mask.sum())
    if poly_area < 100:
        return False, {"mask": np.zeros_like(m), "coverage": 0.0, "axis_dev": None,
                       "in_obb": 0.0, "reason": "OBB框过小"}
    cropped = m & poly_mask.astype(bool)
    raw_sum, crop_sum = int(m.sum()), int(cropped.sum())
    coverage = crop_sum / poly_area
    in_obb = crop_sum / max(raw_sum, 1)
    info = {"mask": cropped, "coverage": coverage, "axis_dev": None, "in_obb": in_obb}
    fails = []
    if crop_sum < 10:
        info["reason"] = f"裁后像素不足(覆盖率{coverage:.0%})"
        return False, info
    if in_obb < leak_max:
        fails.append(f"mask{in_obb:.0%}在OBB外(泄漏)")
    axis = mask_long_axis(cropped.astype(np.uint8))
    if axis is not None:
        cx, cy, w, h, r = obb
        long_dir = (np.array([math.cos(r), math.sin(r)]) if w >= h
                    else np.array([-math.sin(r), math.cos(r)]))
        dev = math.degrees(math.acos(min(abs(float(axis @ long_dir)), 1.0)))
        info["axis_dev"] = dev
        if dev > axis_dev_max:
            fails.append(f"轴向偏差{dev:.0f}°>{axis_dev_max:.0f}°")
    if coverage < coverage_min:
        fails.append(f"覆盖率{coverage:.0%}<{coverage_min:.0%}")
    if fails:
        info["reason"] = "分割质量不足:" + ",".join(fails)
        return False, info
    return True, info


class TippingJudge:
    """倒伏判断。

    seg 模式:mask 长轴与该处重力向上向量的夹角 > angle_thresh 判倒伏(最稳)。
    OBB 模式:旋转框长轴与重力向量夹角(标注量小于 seg,同样免受俯拍角影响)。
    bbox 模式:只有水平检测框时,用框高/宽比做启发式;相机俯仰较大时需重调阈值。
    """

    def __init__(self, gravity, angle_thresh=45.0, aspect_thresh=1.2):
        self.gravity = gravity
        self.angle_thresh = angle_thresh
        self.aspect_thresh = aspect_thresh

    def judge_by_mask(self, mask):
        """返回 (是否倒伏, 夹角角度, mask 质心);mask 太小无法判断时返回 (None, None, None)。"""
        ys, xs = np.nonzero(mask)
        if len(xs) < 10:
            return None, None, None
        axis = mask_long_axis(mask)
        if axis is None:
            return None, None, None
        center = (float(xs.mean()), float(ys.mean()))
        up = self.gravity.up_at(*center)
        cos = abs(float(np.dot(axis, up)))
        angle = float(np.degrees(np.arccos(np.clip(cos, 0.0, 1.0))))
        return angle > self.angle_thresh, angle, center

    def judge_by_obb(self, cx, cy, w, h, r):
        """OBB 模式:旋转框长轴与该处重力向上向量的夹角。r 为 xywhr 的旋转角(弧度)。

        射影几何保证:直立瓶的轴向投影必过竖直消失点,与局部 up 向量共线;
        倒伏则偏离。2D 夹角数值不等于 3D 倾角,阈值按图像空间经验调。
        ultralytics 的 xywhr 已归一到 w>=h(长边为 w),此处仍按通用公式兜底。
        """
        long_dir = (
            np.array([math.cos(r), math.sin(r)])
            if w >= h
            else np.array([-math.sin(r), math.cos(r)])
        )
        up = self.gravity.up_at(cx, cy)
        cos = abs(float(np.dot(long_dir, up)))
        angle = float(np.degrees(np.arccos(np.clip(cos, 0.0, 1.0))))
        return angle > self.angle_thresh, angle

    def judge_by_3d(self, bottle_points, elongation_min=2.0):
        """3D 模式:瓶身点云 PCA 长轴与 3D 重力向量夹角(度)。免疫 2D 投影盲区。

        返回 (是否倒伏, 夹角角度, 伸长比)。伸长比 = 点云协方差前两大特征值之比,
        低于 elongation_min 说明点太"团"(mask 泄漏到背景或瓶子几乎正对镜头),结果仅供参考。
        """
        pts = np.asarray(bottle_points, dtype=np.float64)
        if len(pts) < 50:
            return None, None, None
        c = pts.mean(axis=0)
        cov = np.cov((pts - c).T)
        eigval, eigvec = np.linalg.eigh(cov)
        axis = eigvec[:, int(np.argmax(eigval))]
        elong = float(eigval[-1] / max(eigval[-2], 1e-12))
        up = self.gravity.gravity3d
        cos = abs(float(np.dot(axis, up)))
        angle = float(np.degrees(np.arccos(np.clip(cos, 0.0, 1.0))))
        return angle > self.angle_thresh, angle, elong

    def judge_by_geometry(
        self,
        mask,
        *,
        rule="2d_cyl",
        min_points=50,
        min_whole_points=0,
    ):
        """Judge one mask with the normal-aware geometry rules.

        ``self.gravity`` must be a :class:`verify3d.gravity.MoGeGravity` object
        with a current point map, 3D gravity vector, focal length and lazily
        computed normals.  Returns the full decision dict from
        :func:`verify3d.geometry.judge_mask_geometry`.
        """
        from .geometry import judge_mask_geometry

        est = self.gravity
        if est is None or getattr(est, "points", None) is None:
            raise RuntimeError("geometry judgement needs a current MoGe point map")
        if getattr(est, "focal", None) is None or getattr(est, "gravity", None) is None:
            raise RuntimeError("geometry judgement needs focal length and 3D gravity")
        normals, normal_valid = est.ensure_normals()
        return judge_mask_geometry(
            mask,
            est.points,
            est.valid,
            normals,
            est.gravity,
            est.focal,
            rule=rule,
            angle_threshold=self.angle_thresh,
            min_points=min_points,
            min_whole_points=min_whole_points,
            normal_valid=normal_valid,
        )

    def judge_by_bbox(self, bbox):
        """bbox 模式:返回 (是否倒伏, 框高/宽比)。"""
        x1, y1, x2, y2 = bbox
        aspect = (y2 - y1) / max(x2 - x1, 1e-6)
        return aspect < self.aspect_thresh, aspect
