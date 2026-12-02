# 用可以扫参的三维条纹标记重建 VDATA

要复现**指定 Z 高度的实际水平边缘**，现在可以使用 [水平截面转换程序](horizontal_model.py)。程序从原始 VDATA 独立读取累积材料占比，可以在新的高度切片、沿 Y 调整可分离侧壁的短尺度起伏，或生成 RCWA 的材料几何。默认保留原始 Z 层和全部占比。取出轮廓后，`--simplify-nm` 单独控制交给 CAD 的折线精简程度。两份裸硅在 0.5 nm 容差下通过了 532 nm 配对验证；共形双膜的 0.5 nm 超出位置门槛，0.1 nm 通过。完整的切片对照、命令、材料范围和精度见 [不同高度的边缘如何保真](horizontal_edges/report.html)。

跨晶圆验证、结果图和适用条件见 [教材式报告](report_textbook.html)。新拟合入口会根据体素识别条数、条中心、硅顶和沟底。对于与原 3 条 AH53 模板接近的输入，程序用同一组厚度截面的材料误差比较两种拟合，再选择得分较低的一种。选择过程只使用几何数据。最终对准精度由成对光学计算判断。

每次拟合从一份原生 VDATA 提取硅和可选的平坦化双膜。拟合输出的 `model.json` 是可编辑参数，`coefficients.npz` 存放形貌系数和坐标。两个文件放在同一目录。生成器从这两个文件重建三维截面，再输出给 Lumerical 的几何。实际求解使用本机 Lumerical 及项目已有的求解适配器。

## 从拟合到扫描

在 PowerShell 中使用已经安装依赖的 Python 环境。

```powershell
Set-Location 'D:/CoventorProjects/AH53_Parametric_Mark'
$markPython = 'D:/CoventorProjects/VDATA_Standalone_Validation/.venv/Scripts/python.exe'
$markSource = 'D:/CoventorProjects/AH53_RCWA_Multifilm_Convergence/process/planar_varied/AH53_films.vdata'
& $markPython mark_model.py fit $markSource my_calibration
& $markPython mark_model.py generate my_calibration/model.json my_model --budget 512 --solve
& $markPython mark_model.py sweep my_calibration/model.json my_roughness_sweep silicon.ler.scale 0 0.5 1 --budget 512 --solve
& $markPython mark_model.py validate my_calibration/model.json my_geometry_check --vdata $markSource --budget 512
```

去掉 `--solve` 只生成带材料的 `import_stack.lsf`、对应 MAT 和分层清单。带 `--solve` 的结果目录还包含可直接载入的 FSP、光学数据 MAT、具体波长、阶次及相位参考。输出目录可以复用同一次生成。如果更换几何输入，请另建输出目录。拟合与几何验证调用独立 VDATA 解码器，参数生成通过 NumPy 和截面多边形实现。

如果这轮只扫覆盖膜，可以选用报告中通过 K=217 验收的原硅与参数膜组合。原硅从已经保存的 RCWA 分层几何载入。以下命令把氮化硅平均厚度设为 35 nm，使用截面面积校正后的薄膜模型。

```powershell
$nativeSilicon = 'D:/CoventorProjects/AH53_RCWA_Multifilm_Convergence/adaptive/geometry/adaptive_60/manifest.json'
& $markPython mark_model.py generate area_calibration/model.json film_35nm --native-silicon $nativeSilicon --set films.nitride_thickness_nm=35 --solve
```

可在 `validate` 中加上 `--native-rcwa FLAT VARIED`，两个目录各自含原始 Lumerical 的 `report.json` 和 `optical_results.mat`。程序会生成同分层的参数平膜与起伏膜，与两份指定结果比较。

## 参数的含义

| 参数 | 操作与单位 |
|---|---|
| `silicon.line_width_nm` | 三维硅条参考线宽，nm。左右边分别按半个增量移动。 |
| `silicon.pitch_nm`、`length_nm`、`bar_count` | 条纹间距、长度和条数。中心位置由 `center_x_um` 与 `center_y_um` 决定。 |
| `silicon.top_nm`、`depth_nm` | 硅顶高度和名义刻蚀深度，nm。对已拟合垂直轮廓进行坐标变换。 |
| `silicon.sidewall_angle_left_deg`、`sidewall_angle_right_deg` | 相对水平面度数。与 90° 的差控制展宽方向的斜率变化。 |
| `silicon.corner_top_nm`、`corner_bottom_nm`、`bow_nm` | 在已拟合侧壁上附加顶部收进、底部圆角或中段鼓出量，nm。 |
| `silicon.floor_scale` | 沟底变化的比例。 |
| `silicon.ler.mode`、`scale` | `"replay"` 缩放原样品拟合出的短尺度残差，保留各处起伏相位。加上长尺度弯曲后，整边去线性趋势 RMS 由几何量测给出。 |
| `silicon.ler.rms_nm`、`correlation_length_nm`、`seed` | `"random"` 模式的目标幅度、沿边相关长度和种子。可读取左右边与不同深度的相关参数。 |
| `films.oxide_top_nm` | 氧化硅上表面的平均绝对高度，nm。硅条上覆盖厚度可用它减去硅顶高度计算。 |
| `films.nitride_thickness_nm` | 氮化硅平均垂直厚度，nm。改变它会移动氮化硅外表面。 |
| `films.oxide_variation_scale`、`nitride_variation_scale` | 氧化硅顶面与氮化硅厚度在 XY 上的起伏幅度。 |

`--budget` 有 0、64、256、512 四档，用于控制在基础截面和双膜低阶系数之上保留多少补充形貌系数。原版 AH53 基准比较用 `--matched` 锁定与原体素工程相同的分层。改变线宽、深度、膜面起伏等一般用自动生成分层。新同类 mark 可用 `fit --nominal 自己的名义布局.json` 指定初始条数、参考中心、尺寸和高度。实际条纹须在超胞内闭合，各材料界面要能按源占比识别。

## 保留原轮廓后编辑

共形双膜、带局部台阶的膜堆和强粗糙硅样品可以用保存截面轮廓的方式重建。该模式保存每层的边界和材料。它支持 X 方向周期平移、局部活跃深度范围的 Z 比例变化，以及裸硅轮廓的法向偏移。各项编辑都有实际几何检查。后续生成只读 `retained.json` 和配套 `sections.npz`。这两个文件通常比紧凑模型大。若轮廓偏移导致孔洞数或连通分量变化，程序会报告对应的层。

```powershell
& $markPython retained.py fit $markSource saved_sections --step-nm 10
& $markPython retained.py generate saved_sections/retained.json shifted_sample --shift-nm 62.5 --solve
```

`--step-nm` 指从原体素抽出的 RCWA 水平截面间距。原始数据的体素栅距可在 `retained.json` 中查看。当前材料映射覆盖 Si、SiO₂、Si₃N₄ 和空气，并保留原材料表。无连续硅衬底的模型可输出几何。当前 RCWA 适配器的入射和材料检查面向从空气入射到硅衬底的工况。

## 精度与来源

几何验证以原生体素占比、分层轮廓、近顶边缘、端部和膜面分别量测。报告中的留出 Y 区段与模型拟合使用的区段分别标记。光学验证用原始与拟合的平坦组和起伏组。每个四件对比使用相同波长、相位原点、周期、横向网格、傅里叶阶数与界面列表。简化层尺寸与原生工艺的 10 nm 体素大小是两个数量。扫描允许沿几何空间修改参数，原生工艺配方的预测需要独立校准。

本例原文件在 `D:/CoventorProjects/AH53_RCWA_Multifilm_Convergence/process/planar_varied/AH53_films.vdata`。相关读取逻辑由 `VDATA_Standalone` 提供，Lumerical 分层与相位比较复用 `AH53_RCWA_Multifilm_Convergence` 和 `AH53_RCWA_Optimization`。内部数值以 µm 表示坐标，导出给 Lumerical 时换算为 m。
