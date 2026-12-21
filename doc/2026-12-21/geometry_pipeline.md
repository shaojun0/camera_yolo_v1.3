# verify3d 法向圆柱 / 2D minrect 几何规则接入

## 背景

`verify3d` 原有 3D 链以 PCA 主轴为主，矮胖瓶或俯拍端面盘容易把径向方向
当成瓶轴。本轮把独立几何实验中的法向圆柱和 2D 轮廓规则接入现有
`verify3d` 管线，默认 `geometry_rule="pca"` 保持原有行为。

## 新增模块

- `verify3d/geometry/estimators.py`：PCA/trimmed PCA、OLS、normal-side
  RANSAC、法向圆柱 `normal_cylinder_axis`、侧壁圆柱 LS、cap、MEC、
  2D PCA/minrect/对称轴等方向估计器。
- `verify3d/geometry/normals.py`：MoGe 点图中心差分法向。
- `verify3d/geometry/features.py`：按 mask 计算 2D/3D 特征。
- `verify3d/geometry/rules.py`：2D AND 3D、2D fallback、cap/veto、
  整 mask、小样本门、特征值比值切换等规则。
- `verify3d/geometry/pipeline.py`：单 mask 的完整几何判定入口。

## 管线接入

1. `MoGeGravity.ensure_normals()`：按需缓存点图法向，PCA 默认链不计算。
2. `TippingJudge.judge_by_geometry(mask, rule=..., min_points=...,
   min_whole_points=...)`：调用新几何规则。
3. `OxygenTank3DStrategy` 新增参数：

```python
OxygenTank3DStrategy(
    geometry_rule="2d_cyl",          # pca / 2d / 2d_cyl
    geometry_min_points=50,
    geometry_min_whole_points=2000,  # 可选全局小样本门
    confidence=0.30,                 # 与最终验证工作点一致的检测置信度
)
```

`geometry_rule="2d_cyl"` 的判定为：2D min-area rectangle 长轴与重力的
夹角超过阈值，且至少一个点数达标的 3D 簇的法向圆柱轴也超过阈值；
`geometry_min_whole_points` 再要求整 mask 的深度滤波点数达到门限。
`geometry_rule="2d"` 只使用 2D minrect。

默认仍是 `geometry_rule="pca"`，原有 OBB/bbox 哨兵、2D fallback 和
PCA 行为不变。

## 测试

```bash
python -m unittest discover -s tests -v
python _test_cylinder.py
python _test_oxygen3d.py
python _test_obb_parse.py
```

新增测试覆盖：合成法向圆柱、2D minrect、特征提取、2D/2D+圆柱规则、
小样本门、特征值切换、法向懒计算、`TippingJudge` 接入和
`OxygenTank3DStrategy` 的几何路径。

## 说明

- `cylinder_ls_axis` 需要 `scipy`，未安装时该函数返回 `None`；本轮
  默认接入的 2D+法向圆柱规则不依赖 scipy。
- 独立 CylinDeRS 几何实验中，`conf=0.30 + whole n>=2000` 的
  fallen/standing F1 为 0.3164/0.8024；该结果来自 YOLOv8s-seg
  mask 与修正标签的离线重放，本仓库 SAM3+OBB 管线需另行复测。
