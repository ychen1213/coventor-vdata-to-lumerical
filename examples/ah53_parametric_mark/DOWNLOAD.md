# AH53 三维参数化与水平截面优化完整归档

本归档包含 AH53 参数化模型、水平截面重建和精简、几何与光学验证。公开仓库为 [coventor-vdata-to-lumerical](https://github.com/ychen1213/coventor-vdata-to-lumerical)。

## 打开报告和工程

- 解压完整 ZIP，保持各目录的相对位置。用浏览器打开 `AH53_Parametric_Mark/horizontal_edges/report.html` 查看最新逐层轮廓、减面与共形膜 RCWA 实验。上一轮参数化验证见 `AH53_Parametric_Mark/report_textbook.html`。
- 已保存的 `AH53_RCWA.fsp` 可用 Lumerical 直接打开。配对的 `optical_results.mat`、求解报告及几何包保留在原子目录。
- 历史 LSF 和日志记录了原工作站的路径。换目录时，可用包内模型重新生成可运行的 LSF 和 MAT 到新目录。已导出的历史文件和 SHA-256 清单保留原始字节。

## 从原始 VDATA 复跑

以下命令在 Windows PowerShell 中执行。进入解压的顶层目录后运行。几何转换仅使用 Python 与开源库。需要实际求解时，本机需有可用的 Lumerical RCWA，并设置其 `lumapi.py` 所在目录。验证时使用 Lumerical 2025 R2。

```powershell
py -3.12 -m venv .venv
$ah53Python = (Resolve-Path ./.venv/Scripts/python.exe).Path
& $ah53Python -m pip install -r requirements.txt

Set-Location ./AH53_Parametric_Mark
$ah53Input = '../AH53_Si_300nm_Nonideal/AH53_Si_300nm_Nonideal.vdata'
& $ah53Python horizontal_model.py fit $ah53Input my_profile
& $ah53Python horizontal_model.py slice my_profile/horizontal.json my_z240.json --z-nm 240
& $ah53Python horizontal_model.py generate my_profile/horizontal.json my_rcwa --simplify-nm 0.5
```

若要重跑 Lumerical，设置 `$env:LUMERICAL_API_PYTHON` 为本机 Lumerical Python API 文件夹，使用新的输出目录执行 generate，并追加 `--solve`。共形双膜样品采用本轮实测通过的 0.1 nm 导出容差。

`PUBLICATION_MANIFEST.json` 记录完整项目、外部依赖和原始样品的逐文件路径、字节数与 SHA-256。下载包校验见 Release 的 `SHA256SUMS.txt`。原项目所有源码、资料与仿真产物均保留。Python 字节码缓存单独排除。附带直接引用的自建或合成 VDATA 及复跑所需的共享脚本、参考解。两个来自软件自带演示晶圆的外部测试样本仅保留结果和原出处。
