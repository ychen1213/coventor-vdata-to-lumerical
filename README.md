# Coventor VDATA → Lumerical：独立转换器与图文教程

将已经导出的 Coventor VoxelXML `.vdata` 读取为材料/占比数组，独立重建三角表面，输出 STL、索引三角 MAT 或共面多边形 MAT 及 Lumerical 导入脚本。支持流式裁剪、不减面、无损网格压缩、锁边界的规则平面优化、严格共面合并和可选 QEM 减面。

**转换过程无需 Coventor SDK、Coventor 安装或商业许可证，只使用普通 Python 与开源库。** 当前支持已经核验的 VoxelXML 编码，不能承诺读取任意版本、任意内部格式的 `.vdata`。真实 VDATA 文件由使用者提供，也可用仓库的人工小样演练。

当前版本 **0.4.0**，更新日期 **2026-10-28**。新增严格共面多边形出口：复用已有重建表面，减少交给 CAD 的面片；可选清理未引用顶点。默认表面重建不变，不自动启用合并或 QEM。先看[共面路线的原理与操作](docs/coplanar.html)及[版本变化](CHANGELOG.md)；上一版的流式裁剪、旧平面重三角化和活跃块提取见 [v0.3.0 升级报告](docs/upgrade_v030.html)。

可选示例演示如何对 AH53 的六条长侧壁逐高度拉直、局部减面并导出到 Lumerical。详见[侧壁拉直与局部减面](examples/ah53_sidewall_straightening/README.md)。

**AH53 三维参数化与水平截面优化（2026-12-02）**收录了按高度提取原始轮廓、调整侧壁形貌、简化多材料截面和配对 RCWA 验证的代码及报告。完整 ZIP 包含模型、原始试验 VDATA、Lumerical 工程和结果。详见[下载与复跑说明](examples/ah53_parametric_mark/DOWNLOAD.md)和[公开 Release](https://github.com/ychen1213/coventor-vdata-to-lumerical/releases/tag/ah53-parametric-2026-12-02)。

## 先安装，再完成第一次转换

以下命令在 Windows PowerShell 中执行。已验证环境为普通 **CPython 3.12**；项目声明支持 Python 3.10+，其他版本和系统仍取决于开源依赖的可用性。没有安装 Coventor 或 Lumerical，也可以完成这里的转换。

```powershell
git clone https://github.com/ychen1213/coventor-vdata-to-lumerical.git
cd coventor-vdata-to-lumerical

py -3.12 -m venv .venv
$toolPython = ".\.venv\Scripts\python.exe"
& $toolPython -m pip install -r requirements.txt
& $toolPython run.py --help
```

也可以在 GitHub 选择 **Code → Download ZIP**，解压后进入包含 `run.py` 的目录，从 `py -3.12 -m venv .venv` 开始执行。无需激活虚拟环境，后续命令都明确使用这个解释器。

没有自己的输入文件时，先生成人工小样。这个步骤仅写入一个用于演练的简单 VDATA，**不执行工艺仿真，也不是实际 AH53**：

```powershell
& $toolPython examples/make_sample.py outputs/sample.vdata
$inputVdata = ".\outputs\sample.vdata"
$outputDir = ".\outputs\sample_compact"
```

处理自己的文件时，把 `$inputVdata` 换成输入的完整路径，把 `$outputDir` 换成新的输出目录，再执行：

```powershell
# 读取文件结构、尺寸、坐标和材料表，不解压体素
& $toolPython run.py inspect $inputVdata

# 根据材料占比重建表面，不减面，以紧凑格式保存
& $toolPython run.py convert $inputVdata `
  --output $outputDir --surface fraction --storage compact
```

输出目录必须不存在或为空。`fraction` 决定怎样推断表面；`compact` 决定怎样保存已经生成的网格，两者控制不同步骤。该命令保留原始材料记录，并生成包含全部三角面的 `.vmesh`；**此时还没有生成 STL**。

接下来按用途选择一条路线：

| 用途 | 下一步命令 | 结果 |
|---|---|---|
| 传统 STL 导入 | `& $toolPython run.py export-stl $outputDir` | 展开 STL，更新 `import_lumerical.lsf`；在 Lumerical 中执行该脚本 |
| 旧版三角 MAT，保留兼容入口 | `& $toolPython run.py export-planar $outputDir` | SciPy MAT v5；本机 Lumerical 2025 R2 实测无法 `matlabload`，优先使用下面的新出口 |
| 共面多边形导入 | `& $toolPython run.py export-coplanar $outputDir` | 合并严格共面单环面，生成 `*_coplanar.mat`、`import_lumerical_coplanar.lsf` 和报告 |
| 多边形并清理未引用顶点 | `& $toolPython run.py export-coplanar $outputDir --compact-vertices` | 另存 `*_coplanar_compact.mat`、独立脚本和报告，保留前一种输出 |
| 自研程序使用材料数组 | 无需继续导出表面 | 读取 `voxels.npz` 与 `voxel_metadata.json` |
| 自研程序使用紧凑三角网格 | 无需展开为 STL | 使用 `vdata_standalone.storage` 读取 `.vmesh` |

这两类 MAT 都保存表面几何，**不是三维二值体素掩模 MAT**。`export-planar` 保留全部三角面并写旧 SciPy MAT v5；`export-coplanar` 用多边形表达符合条件的平面片，改写 **MATLAB v7.3 / HDF5**。同为 `.mat` 后缀不保证内部格式相同。本机 Lumerical 2025 R2 已拒绝测试中的压缩／非压缩 SciPy v5，而能读取其内置 `matlabsave` 的 HDF5 文件；因此新操作优先选 `export-coplanar`，实际新文件导入仍以[本轮验证记录](docs/coplanar.html#limits)为准。

本轮已实际运行正式程序为完整 AH53 网格生成的两版 LSF，完成 CAD 导入、保存与重开；未进行电磁求解。共面版 578,836 个面，顶点清理版由 1,231,531 顶点减至 846,499，FSP 由约 48.36 MB 降至 39.12 MB。每版只测一次，不能宣称清理版更快；详细范围见[本轮实测](docs/coplanar.html#current-validation)和[公开验证摘要](docs/evidence/v040_validation.json)。

另已从原始完整 AH53 VDATA 实际完成一条 `convert` 命令，**显式指定 `--storage compact --planar-optimize --coplanar --compact-vertices`**，得到 9 个文件；解码／重建／旧平面优化／归档与共面出口阶段合计约 103.53 秒，不含 CAD。其 VMESH 顶点、面、位移及 MAT 四数组均逐字节等于已完成上述 CAD 验证的来源，因此未重复运行相同几何的 CAD。原始 VDATA 哈希不变。此处旧 `--planar-optimize` 是明确开启的额外步骤，不是 `--coplanar` 隐含行为。

这些命令不启动 Lumerical、不保存 `.fsp`，也不执行电磁求解。在 Lumerical 中导入几何后，还需设置材料、计算区域、光源、边界、网格和监视器，才能运行仿真。

## 按完整转换过程阅读教程

[完整图文教程](docs/tutorial.html)可离线阅读。GitHub 通常显示 HTML 源码；请下载或克隆仓库，用浏览器打开本地 `docs/tutorial.html`，保留同目录的 `assets`。

教程先建立完整过程，再解释每项改进所在的位置：

```text
已经完成工艺仿真的 VDATA
  → 解码材料、占比与坐标
  → 推断界面，生成顶点和三角面
  → 保存为 VMESH / STL / 索引 MAT
  → 在 Lumerical 中建立材料几何对象
  → 配置仿真并映射到 Yee 网格，随后求解
```

其中有两个具体、连续的推导：

- **体素怎样变成三角形**：用 20 nm、25% 硅的例子，从八个体素中心、边上的插值交点讲到四个顶点、两个三角形，再解释 STL 怎样记录它们。附逐步交互图和可运行的小例子。
- **STL 怎样成为可运行的 Lumerical 模型**：从封闭边界与材料指定，讲到仿真设置、Yee 网格及界面处理，区分几何文件、FSP 工程与求解器数组。

理解基础过程后，再看 `plane` / `vof` 改变了什么、无损存储和 QEM 减面各改变什么、误差数字怎样解释。最后沿同一输入和输出目录完成操作；编码、公式与源码结构放在可展开附录。

## 已有表面怎样进一步减轻 CAD 导入

把 STL 改成索引 MAT 可以减少重复坐标，但 CAD 仍需处理原来的每一个三角面。v0.4 增加下一步：将同向、连通、**严格共面且具有单环边界**的三角形改记成一个多边形。可处理单环凹轮廓；保留全部边界顶点和边。含孔等多环片区保留原三角形。判定采用现有浮点坐标的精确关系、零容差，不把近似平面压平。

```powershell
# 先复用已有转换目录；无需重读原 VDATA
& $toolPython run.py export-coplanar $outputDir --min-faces 2

# 再生成可并排比较的清理版：仅删去没有面引用的顶点并重编号
& $toolPython run.py export-coplanar $outputDir --min-faces 2 --compact-vertices

# 从 VDATA 开始，也能一次生成该出口；输出目录须全新
& $toolPython run.py convert $inputVdata `
  --output ".\outputs\coplanar_compact" --storage compact `
  --coplanar --coplanar-min-faces 2 --compact-vertices
```

普通版生成 `meshes/material_NNNN_coplanar.mat`、`import_lumerical_coplanar.lsf` 和 `coplanar_report.json`；清理版使用 `_coplanar_compact.mat`、`import_lumerical_coplanar_compact.lsf`、`coplanar_compact_report.json`，不会替换普通版或原三角网格。清单和文件哈希同步更新。需要材料映射时，给 `export-coplanar` 加 `--material-map "$outputDir\material_map.json"`。

MAT 用 CSR 形式保存变长多边形边界，LSF 在本机 Lumerical 中还原嵌套 cell，再调用 `addplanarsolid(vertices, facets)`。几何处理采用开源 Shapely；v7.3 文件由开源 `hdf5storage` / `h5py` 写入，不依赖 MATLAB 安装或 SDK。Python 中检查新 MAT 用 `hdf5storage.loadmat`，不沿用 SciPy 的 v5 读取例子。操作、数组示例、旧实验基准和限制见[连贯的共面教程](docs/coplanar.html)。合并保留的参照是已有重建表面；它不会恢复原始文件中缺少的界面信息，也不意味着 FDTD 求解器内存随 CAD 内存同比下降。

## v0.3.0 怎样进一步节省转换时间和空间

这次升级分别作用于读取、表面提取和已有平面的三角划分，三个步骤可以独立选择。

**裁剪会自动采用流式 ROI 保存。** 原来是分块解压后存下整个源数组，再切片；现在仍解压并校验全部源记录，但只保存命中的 XYZ 范围。三通道占比/材料字节及可选 PlaneEquations 均保持源记录，不改成单材料标签。下面的范围仅示范命令形式，必须按自己的 `inspect` 结果填写：

```powershell
& $toolPython run.py convert $inputVdata `
  --output ".\outputs\roi_compact" --storage compact `
  --crop-um 22.6 25.4 -1 1 -0.5 0.5
```

范围以输入世界坐标的微米为单位，边界必须落在原始体素面上。ROI 外的非法材料、占比及已解码平面仍会导致拒绝；`--max-raw-gib` 继续限制完整源的解码字节数。源元数据仍描述完整源，新增 `region_metadata` 描述返回数组；输出 `voxel_metadata.json` 的尺寸、原点描述所选区域。该优化减少不需要的缓存和驻留数据，同一 ROI 的表面不因读取方式改变。

**规则平面可显式重新划分三角形。** 在一个实际导出实体上增加 `--planar-optimize`：

```powershell
& $toolPython run.py convert $inputVdata `
  --output ".\outputs\planar_compact" --storage compact `
  --planar-optimize --planar-min-faces 128

# 已经有 VMESH 或本程序的索引 NPZ 时，直接优化该网格，无需重读 VDATA
& $toolPython run.py optimize-mesh ".\outputs\sample_compact\meshes\material_0002.vmesh" `
  --output ".\outputs\material_0002_planar.vmesh" --min-faces 128
```

优化器寻找严格位于 `X=常数`、`Y=常数` 或 `Z=常数` 平面的同向连通面片。只有单环、凸轮廓、满足闭合及几何检查的面片才替换；原边界上的每个顶点与边都保留，内部改为中心扇形连接。孔洞、凹轮廓、倾斜面和曲面保持原划分。默认面数门槛为 128，`convert --planar-min-faces` 至少为 4。

这里保留的是符合条件的**已有平面所覆盖的几何区域**，顶点和三角面数组会改变；这与 VMESH 的逐比特无损压缩是两种操作。它不会修复重建误差，也不保证全局没有自相交；中心扇形还可能产生瘦长三角形，实际 CAD 导入表现需要另测。真实完整 AH53 的面数已由 4,984,128 降至 2,463,058，减少约 **50.58%**；最终文件大小、时间与审计以升级报告为准。

`optimize-mesh` 处理一个已有的封闭、绕序一致且无退化面的材料网格，输入可为 `.vmesh` 或包含 `vertices_local_m/faces/translation_m` 的索引 `.npz`，输出为一个新 `.vmesh`，拒绝覆盖。它不修改原转换目录或清单，也不推断这个网格是否与其他材料共用界面。若几种材料互相接触，需要共同约束界面后再优化；不能把每种材料独立优化当作共形方案。

**活跃块提取是可选的时间/内存交换。** `--active-blocks` 用 `32×32×8` 个计算单元的 min/max 判断跳过没有界面的区域，保留共享采样点及邻域，随后仍调用同一次全局 Lewiner MC，不在每个块边缘增加人工封口：

```powershell
& $toolPython run.py convert $inputVdata `
  --output ".\outputs\active_compact" --storage compact --active-blocks
```

它不修改标量场，回归案例中顶点、面索引及平移与原提取逐字节一致；这项策略不减少输出面数，也不跳过前面的材料校验、场重建或后面的网格审计。完整 AH53 的一次提取全阶段测量为 7.184 → 6.751 秒，同时新增约 58.47 MB 的 mask。小 ROI 的 VOF 案例可能更慢，所以默认关闭。性能数字只对应已测案例，不能外推为所有文件的提速比例。

三种操作与 QEM 的关系是：

```text
流式解码所选区域（完整校验源）
  → fraction / plane / vof 构造界面场
  → 全局 MC（可选 active-blocks）
  → 可选 planar-optimize
  → 可选 QEM
  → VMESH / STL / MAT
```

若同时指定 `--planar-optimize --reduction 0.45`，先重划平面，再按**平面优化后的面数**删除约 45%；QEM 仍会改变几何。多材料共形界面、全局包含关系和自动 Mesh Order 尚未实现。

## 不减面、减面与其他重建路线

下面沿用 `$toolPython`、`$inputVdata`。每次重建使用不同的新输出目录。

```powershell
# 只解码材料/占比及支持的平面字段，不生成表面
& $toolPython run.py decode $inputVdata --output ".\outputs\voxels_only"

# 直接输出传统 STL + 索引 NPZ，不减面
& $toolPython run.py convert $inputVdata `
  --output ".\outputs\standard" --surface fraction --storage standard

# QEM 是可选功能，先安装额外开源依赖
& $toolPython -m pip install -r requirements-qem.txt

# 删除约 45% 的面，保留约 55%，并执行几何检查
& $toolPython run.py convert $inputVdata `
  --output ".\outputs\qem_45" --surface fraction `
  --reduction 0.45 --storage compact

# 若需要传统 STL，再展开这个已经减面的网格
& $toolPython run.py export-stl ".\outputs\qem_45"

# 实验性：根据占比和邻域估计局部平面
& $toolPython run.py convert $inputVdata `
  --output ".\outputs\vof" --surface vof --storage compact

# 实验性：必须换成包含已支持 PlaneEquations 的输入
# 当前仅支持一个实际实体与 Air 255 的界面
& $toolPython run.py convert "C:\my_data\with_planes.vdata" `
  --output ".\outputs\plane" --surface plane --storage compact

# 已有本程序格式的索引 NPZ，可直接压缩，不重新重建
& $toolPython run.py pack-mesh "existing\material_0002.npz" `
  --output ".\outputs\material_0002.vmesh"
```

`--reduction 0.45` 相对于进入 QEM 的网格计算：未开平面优化时为新重建网格，开平面优化时为优化后的网格，不能直接对照旧 Coventor 原生 STL 的减面比例。QEM 会改变几何；任何比例都可能因退化面、非流形、拓扑变化或误差检查而被拒绝。可加 `--max-sampled-error-nm 1.0`，拒绝新增采样距离超过 1 nm 的结果；这不是严格的全表面误差上界，也不是光学位置精度保证。

默认仍是 `--surface fraction --storage standard --reduction 0`，`--planar-optimize` 与 `--active-blocks` 默认关闭。`compact` 不隐含减面；`both` 同时输出 STL、NPZ 和 VMESH，不适合节省整个目录的空间。可用 `--crop-um XMIN XMAX YMIN YMAX ZMIN ZMAX` 先转换小范围，参数是输入坐标系中的微米坐标，应根据自己的元数据选择。

Windows 下也可把 VDATA 拖到 `run.cmd` 上。安装好仓库内 `.venv` 后，它会使用这个普通 Python，在输入旁创建带时间戳的新目录，采用默认 `fraction + standard` 路线。已有其他普通 Python 时，可设置 `VDATA_STANDALONE_PYTHON` 为其完整路径；需要紧凑存储、裁剪或减面时使用明确命令。

## 输出文件与坐标

单个实际实体材料、输入不含平面字段时，第一次 `compact` 转换通常输出 **6 个文件**：

```text
sample_compact/
  conversion_manifest.json    来源哈希、方法、体积、审计、限制和文件列表
  voxels.npz                  raw[X,Y,Z,3]，选定范围的原始材料记录
  voxel_metadata.json         尺寸、SI 坐标、材料表和编码规则
  meshes/
    material_0002.vmesh       无损压缩的顶点、面索引及平移
  material_map.json            源材料 ID 到光学材料库名称的映射
  import_lumerical.lsf         STL 路线脚本；尚无 STL 时会阻止执行
```

`0002` 是示例材料 ID。多材料会增加网格文件；有支持的平面字段时另存 `planes.npz` 和 `plane_metadata.json`。`--skip-voxels` 可只保留几何与相关清单，第一次转换通常应保留原始记录。

在上述 6 文件基础上：

- `export-stl` 新增一个 STL，并更新原脚本和清单，单材料示例成为 **7 文件**。
- `export-planar` 新增一个 MAT 和一个 Planar Solid 脚本，单材料示例成为 **8 文件**。
- 两种导出都执行则为 **9 文件**。它们是不同交接方式，不要求全部执行。
- `export-coplanar` 在基础目录上新增每实体一个 MAT、一个共用 LSF、一个共用报告；单材料只执行普通版时共 **9 文件**，再执行清理版则共 **12 文件**。只执行清理版而不生成普通版时也是 **9 文件**。它们同步更新原清单，保留源网格。

默认 `standard` 输出以 STL 和索引 NPZ 替代单个 VMESH，同样条件下基础输出为 7 文件。应以 `conversion_manifest.json` 的状态和文件列表确认实际结果。

坐标约定：

- 体素按 `X,Y,Z` 排列，末尾三个通道为 `fraction_code, material_1, material_2`，不是 RGB。
- `origin_m` 是第一个体素的低角点，单位米；中心为 `origin + (index+0.5)*voxel_size`。
- 索引网格保存局部米制坐标和 `translation_m`，相加得到世界坐标。
- STL 数值使用微米；LSF 使用 `1e-6` 缩放并恢复全局平移。STL 本身不保存标准单位、材料或平移，交接时应保留整个目录。

解码期间的 `.npy` 内存映射缓存是临时文件，成功或失败后关闭并移除。

## v0.2.0 历史测量与存储参照

这里的 MB 按十进制计算。以下保留 v0.2.0 已有 AH53 测量，作为重建和存储参照，不是开启 v0.3.0 平面优化后的结果；v0.3.0 验证和性能请查看[升级报告](docs/upgrade_v030.html)及[验证记录](docs/evidence/v030_validation.json)。不同模型不一定具有相同效果。

| 改进对象 | 已测结果 | 适用边界 |
|---|---|---|
| 不减面的网格存储 | 同一张 4,984,128 面网格：STL 249.21 MB，索引 NPZ 28.55 MB，VMESH 约 **1.91 MB** | VMESH 是压缩归档；1.91 MB 不是原生 STL，也不是整个输出目录大小 |
| 索引 MAT 导出 | 保留相同全部三角面，压缩 MAT 约 **21.03 MB** | 这是 v0.2.0 当时的离线矩阵验证；后续 CAD 与共面路线需查看各自记录 |
| 使用已保存的平面 | 小范围模型中，94 条历史原生射线同 YZ 沿 X 的交点误差 RMS **2.55 → 1.11 nm**，样本最大值 **13.46 → 5.13 nm** | 只评价这些样本，不是全表面误差上界或光学位置误差 |
| VOF 引导重建 | 合成斜平面改善明显；真实 AH53 沿 X 射线 RMS 约 **2.19 nm** | 该真实样例最近表面距离 RMS/P95 略有恶化，总体积一致性也未改善，仍是实验选项 |

VMESH 对生成后的索引网格做逐比特往返检查：float64 顶点位模式、面索引、顺序及平移一致。“无损”以这张网格为参照，不表示恢复 Coventor 原生表面，也不表示保存了 VDATA 所有附加字段。

固定面数的二进制 STL 为 `84 + 50 × 面数` 字节。减少重复记录与可逆压缩能够缩小归档；再次展开为同样面数的 STL 仍会回到相应大小。磁盘大小、转换峰值内存、FDTD 求解器内存是不同指标；相同电磁网格下，几何压缩不会自动缩小 Yee 场数组。

## 表面重建的依据与精度边界

| 模式 | 重建依据 | 当前局限 |
|---|---|---|
| `fraction`，默认 | 把材料体积分数作为体素中心标量，以 0.5 提取等值面 | 格平均占比不能唯一决定界面；中心插值是近似 |
| `vof`，实验性 | 从邻域估计法向，调整局部平面匹配体积占比，再构造界面场 | 方向是估计值；最终表面不保证逐格精确体积守恒 |
| `plane`，实验性 | 读取原有 `PlaneEquations` 的法向与偏移，构造中心距离场并提取零等值面 | 不是逐格精确裁切原平面；仅支持已验证约定及单实体与 Air 255 |

三种方法最终都使用开源 Lewiner marching cubes 生成三角网格。补背景样本使表面闭合，也会在裁剪边界构造人工封口，某些格尺度角点可能圆化或倒角。默认不做 Gaussian 平滑、不使用 QEM；“不减面”仍包含从材料记录重建表面的近似。

已测平面约定为 `n·u=d`，`u` 从体素低角点起算并按格宽归一化，第一材料位于负侧。`plane` 保留原始偏移 `d`，源平面切格体积可能与记录占比不一致，清单会记录差异；该约定不能承诺适用于所有厂商版本。

读取器可处理材料表中的多个材料，默认导出有体积且不是 Air/Void 的材料，也可用 `--materials 2,18` 选择。每种材料独立提取表面，三相交界或极薄层可能有缝隙、重叠或消失，当前不保证严格共形的多材料分区。因此 QEM 和 `convert --planar-optimize` 目前都限制为一个实际导出实体材料。共享界面重建、包含关系和 Mesh Order 自动设置尚未实现，共面出口不会补出这些信息。

## 在 Python 里查看实际材料占比

以下读取初次转换输出的原始记录，不依赖 STL，不会二值化或平滑占比：

```python
import json
from pathlib import Path
import numpy as np

folder = Path("outputs/sample_compact")
with np.load(folder / "voxels.npz", allow_pickle=False) as data:
    raw = data["raw"]
meta = json.loads((folder / "voxel_metadata.json").read_text(encoding="utf-8"))

code = raw[..., 0]
f1 = np.where(code == 129, 1.0, code.astype(np.float32) / 128.0)
material_id = 2  # 根据自己的材料表选择，不一定都是 2
fraction = ((raw[..., 1] == material_id) * f1
            + (raw[..., 2] == material_id) * (1 - f1))

print("XYZ shape:", fraction.shape)
print("Origin in metres:", meta["origin_m"])
print("One XY cross section:", fraction[:, :, fraction.shape[2] // 2])
```

`code=129` 是两个 ID 相同的纯材料记录；其他有效记录第一材料占比为 `code/128`。材料/占比字节保存在 `voxels.npz`，支持的平面单独保存在 `planes.npz`。掺杂数组尚不解码；应继续保存原始 VDATA。

## Lumerical 材料、脚本与 FSP

明确的晶硅名称有 Palik 默认映射，这是光学材料假设，应结合研究确认。未知材料写成 `null`，脚本会阻止导入，需先指定本机材料库中的名称。

编辑输出中的 `material_map.json`，例如：

```json
{"materials": {"id:2": "Si (Silicon) - Palik", "id:18": "SiO2 (Glass) - Palik"}}
```

再按所用路线更新脚本，无需重新解码 VDATA：

```powershell
# STL 已生成时，更新 STL 路线材料映射和绝对路径
& $toolPython run.py lsf $outputDir `
  --material-map "$outputDir\material_map.json"

# 新共面 MAT 普通版；若原来使用清理版，则继续加 --compact-vertices
& $toolPython run.py export-coplanar $outputDir `
  --material-map "$outputDir\material_map.json"
```

移动目录后也应重新生成对应脚本。在正常运行的 Lumerical 中执行脚本、检查材料和截面，再保存 FSP。几何还需映射到求解器网格，网格收敛与光学测量精度须另行验证。

转换器不执行 Coventor 工艺仿真，不生成新的刻蚀结果；不导入 `voxelModeler` / `voxelWafer`，不调用 ModelBuilder、VoxelDataImport 或 MeshExport，不读取或请求商业许可证。写出 LSF 不启动 Lumerical，程序没有商业 CAD 验证入口或 `--verify-fdtd` 开关。

## 格式兼容性与严格拒绝

当前支持已核验的 `VoxelXML → Base64 → !zlib! 压缩块 → 三字节材料/占比记录`，以及已测的小端 float32 四通道平面字段。`.vdata` 扩展名本身不足以确定兼容性。

支持 m、cm、mm、µm/um、nm、Å 等长度单位的 SI 换算，原点单位独立解析。读取器检查损坏 XML、外部实体/DOCTYPE、未知编码声明、材料 ID 重复/缺失、非法占比、压缩块长度、zlib 结束与尾随数据、总字节数及内存限额；不理解的数据会报错。

默认完整源的原始数组上限 8 GiB，可用 `--max-raw-gib` 调整；XML 文件上限 512 MiB。裁剪时仍顺序解压和校验全部源块，仅保存 ROI；尚未实现独立块索引随机读取。XML/base64 文本、表面提取的浮点场及网格也会占内存，流式保存不会使这些工作内存消失。输入较大时先检查尺寸并选择合适的裁剪范围。

## 源码与验证

```text
run.py / run.cmd             命令行与 Windows 拖放入口
convert_vdata.py             兼容入口
examples/make_sample.py      纯标准库人工小样生成器
vdata_standalone/
  reader.py                  独立格式检查、全源校验与流式 ROI 材料记录解码
  planes.py                  全源平面校验、流式 ROI 解码与实验性界面场
  reconstruction.py          VOF/PLIC 引导的占比重建
  meshing.py                 表面提取、可选活跃块 mask、STL 写出和 QEM
  planar_optimize.py         锁边界的严格轴向凸平面重三角化
  storage.py                 全部三角面保留的无损归档与分块读取
  planar.py                  旧版 SciPy MAT v5 三角面兼容出口
  coplanar.py                严格共面片区、单环边界与 CSR 几何检查
  coplanar_export.py         多边形 MAT/LSF、清单、哈希与导出报告
  cli.py                     流程、归档、坐标、材料表与 LSF
docs/tutorial.html           初学者完整图文教程
docs/coplanar.html            从 STL 导入瓶颈到共面多边形与顶点清理
docs/upgrade_v030.html        v0.3.0 升级原理、操作与测量
docs/evidence/v030_validation.json   v0.3.0 验证记录
docs/assets/                教程图片和图示资源
tests/                      自造文件与几何的测试
requirements*.txt            基础、可选和测试依赖
pyproject.toml               包配置与 vdata-convert 命令
```

运行不依赖商业软件的合成测试：

```powershell
& $toolPython -m pip install -r requirements-dev.txt
& $toolPython -m pytest -q
```

v0.4.0 完整回归 **242 个测试及 106 个子测试通过**，正式命令的真实 CAD 验证及范围见[新验证记录](docs/evidence/v040_validation.json)。v0.3.0 的历史数量与实际运行结果仍见[旧验证记录](docs/evidence/v030_validation.json)。旧版新增检查包括 ROI 与全量切片逐字节一致、记录跨块/chunk、ROI 外错误拒绝、源/区域元数据、平面锁边及回滚、活跃块与默认提取一致。真实 plane/vof XYZ 裁剪与 v0.2.0 对照，体素、平面及网格顶点/面索引/平移全部逐字节一致。

历史 v0.2.0 实现验证为 **123 个测试通过，另有 40 个子测试**。测试覆盖格式错误、坐标、几何和归档往返，并实际阻止厂商模块导入、安装目录访问和子进程启动，以检查独立路径。另有 7 个本机真实文件的读取验证，覆盖 um/nm、非零原点、单/多材料、含/不含界面字段；原始字节与独立解码公式相符，已知材料体积与历史量测相符。

这些验证不认证所有 Coventor 版本、原生界面等价性或 10 nm 光学位置精度。教程区分编码、几何、实际 CAD 导入、电磁求解和实验测量的验证层次。

## 作者本机 AH53 案例路径

下表仅解释教程和历史测量的本机案例，**其他使用者无需建立这些目录**。安装运行使用文首相对路径和自己的输入；真实输入与大型输出不随软件仓库分发。

| 本机路径 | 用途 |
|---|---|
| `D:\CoventorProjects\VDATA_Standalone` | 独立转换器开发目录 |
| `D:\CoventorProjects\AH53_Si_300nm_Nonideal\AH53_Si_300nm_Nonideal.vdata` | 已完成工艺仿真的 AH53，完整文件不含 PlaneEquations |
| `D:\CoventorProjects\AH53_FDTD_Alternatives\native_probe\native_crop_with_planes.vdata` | 含已保存平面的裁剪样例 |
| `D:\CoventorProjects\VDATA_Standalone_Validation` | 普通 Python 验证环境、测量与临时输出 |

方法依据：[scikit-image marching cubes](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.marching_cubes)、[fast-simplification](https://pyvista.github.io/fast-simplification/)、[Garland–Heckbert QEM](https://www.mgarland.org/research/quadrics.html)。这些是公开算法与开源实现，不是 Coventor 命令。
