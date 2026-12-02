# 跨样品几何基准的复现

实验比较同一份 VDATA 在两代紧凑模型中生成的几何。旧版固定在 `before` 快照，更新版从样品推断条纹中心、数量和刻蚀范围。旧版的 12 条大视场使用已知版图中心。旧版的平坦化起伏双膜重用上一轮交付的校准模型。其余旧版样品重新拟合并采用已交付的端部校正规则。

| 样品代码 | 来源 |
|---|---|
| `ideal20`、`wide20` | 20 nm 原生工艺导出。包含 16×28 µm 三条结构和 72×28 µm 四组三条结构。 |
| `smooth20`、`rough20` | 20 nm 原生工艺导出。光刻胶噪声分别关闭和设置为 60 nm RMS。最终硅长边的 RMS 由体素另行量测。 |
| `low25_10`、`low75_10`、`low75_20` | PR 噪声输入 0.5 nm 的原生样品。前两项固定 10 nm 体素、扫描末段刻蚀横纵比。后两项保持横纵比 0.75、改变工艺网格。 |
| `planar_anchor`、`planar_flat` | 当前低 LER 硅基底上的两份填沟双膜。顶膜分别有缓慢起伏和近水平面。 |
| `conformal`、`local_recess` | 两种双膜工艺输出。覆盖层随底层起伏，局部凹槽另有一个横向掩模。 |
| `irregular` | 合成不规则几何，用于核验超出条纹模型范围时的识别。 |

每个样品记录了原始文件位置、体素间距、材料、SHA-256 和运行状态。快速体积列用每个原生体素高度的中心点作为 Z 积分采样，并在 XY 中按足迹面积计算硅占比。固定截面比较对两代模型统一使用原版图的边缘窗口与相同 Z 高度。该比较以原生硅占比 0.5 等值轮廓为参照。体积分量会受 Z 积分点数量影响，近水平沟底尤其敏感。

合成不规则结构和无法用单值高度描述的覆膜可由保留截面模式生成。另一个独立程序读取实际写出的 Lumerical MATLAB 几何包，重新合并每层每个材料的多边形，再与 VDATA 归档的等值截面比较。结论限于已采样的水平截面及这些材料组合。

```powershell
Set-Location 'D:/CoventorProjects/AH53_Parametric_Mark/generalization'
$markPy = 'D:/CoventorProjects/VDATA_Standalone_Validation/.venv/Scripts/python.exe'
& $markPy .\geometry_matrix.py before
& $markPy .\geometry_matrix.py after
& $markPy .\geometry_matrix.py wide-default
& $markPy .\geometry_matrix.py before --fixed-sections
& $markPy .\geometry_matrix.py after --fixed-sections
& $markPy .\geometry_matrix.py summarize
& $markPy .\retained_geometry_check.py
```

更新后的结果记录在 `geometry_matrix.csv` 和 `geometry_matrix.json`。逐样品结果和模型留在 `geometry_matrix/<stage>/<case>/`。已保存的运行默认重用。用 `--revision v4` 可明确发起一轮新的拟合，并保留上次的状态。保留截面的核对结果在 `retained_geometry_check.json`。
