# QGV：五学习器质量门控角色归票器

论文 1225 版主方法的最小可运行实现。五个几何学习器各投一张 `+1`
（倒伏）/`-1`（直立）票，质量门控制 `+1` 票能否成立；质量门不通过时，
学习器在其适用域内仍投 `-1`，只有适用域外才以 `0` 弃权。五票按解析权重
`(PCA, 2D, N, R, P) = (1, 4, 2, 2, 8)` 加权，`S > 2` 判倒伏。

公共前置门为 `s_conf >= 0.30` 且整掩码点数 `N_w >= 2000`。`N`/`R` 仅侧视
域（`T > 7°`），`P` 仅俯视域（`T <= 7°`），`2D`/`PCA` 全视域有效；`PCA`
在没有伸长比 `>= 20` 的候选簇时弃权。

## 运行

```bash
python -m qgv.evaluate
```

输出：

```text
split     N  TP  FP  FN      P      R     F1 standingF1 alarms
train 19142 285 376 573 0.4312 0.3322 0.3752     0.8189    661
v2     4914  72  98 146 0.4235 0.3303 0.3711     0.8047    170
```

校验：

```bash
python -m unittest tests.test_qgv -v
```

## 目录

- `voter.py`：五票生成、解析加权与指标。
- `evaluate.py`：读取冻结特征表并复现 V2 / 训练集结果。
- `features/qgv_features_{train,v2}.npz`：1225 版最新一次运行落盘的逐检测
  特征表。`conf` 为检测置信度，`whole_points` 为整掩码点数，`camera_down`
  为相机俯视角 `T`；`pca_angle` / `pca_elong` 为伸长比 `>= 20` 的候选簇中
  最大夹角及其伸长比（无候选时为 NaN）。`event` 编码 `0=fallen`、
  `1=standing`、`2=unknown`，`fallen_gt` / `standing_gt` 为真值总数。
