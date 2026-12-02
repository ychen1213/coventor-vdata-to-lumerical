"""Render the Chinese horizontal-section follow-up from measured geometry and RCWA outputs."""
import csv
from html import escape
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8-sig"))


def rows(path):
    with (HERE/path).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def table(title,columns,data):
    header="".join(f"<th scope='col'>{escape(c)}</th>" for c in columns)
    body="".join("<tr>"+"".join(f"<td>{escape(str(v))}</td>" for v in row)+"</tr>" for row in data)
    return f"<div class='scroll'><table><caption>{title}</caption><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>"


def a(path,title):
    return f'<a href="{path}">{escape(title)}</a>'


def fig(path,caption):
    return f'<figure><img src="{path}" alt="{escape(caption,quote=True)}"><figcaption>{escape(caption)}</figcaption></figure>'


def build():
    mat=rows("plane_metrics.csv")
    exc=rows("coating_check.csv")
    simple=rows("simplification.csv")
    optics=read("optics/summary.json")["rows"]
    coated=[]
    for path in (HERE/"optics/conformal10").glob("xy_*/comparison.json"):
        d=json.loads(path.read_text(encoding="utf8"))
        tol=float(path.parent.name[3:-2].replace("p","."))
        d["tolerance"]=tol
        coated.append(d)
    if not any(r["passes"] for r in coated):
        raise ValueError("Coated positive control or accepted geometry still missing")
    coated.sort(key=lambda d:d["tolerance"])
    accepted=[r for r in coated if r["passes"] and r["tolerance"]>0]
    good=max(accepted,key=lambda r:r["tolerance"]) if accepted else None
    metric=lambda d,k:max(r[k] for r in d["rows"])
    full=[r for r in mat if r["model"]=="full"]
    old=[r for r in mat if r["model"]=="previous" and r["case"]=="rough20" and r["channel"]=="0"]
    stride=[r for r in mat if r["model"]=="stride2" and r["case"]=="rough20" and r["channel"]=="0"]
    extract=lambda rs,z:next(r for r in rs if float(r["z_nm"])==z)
    short=read("wall_edits.json")["strong"][2]
    assert short["z_nm"]==350
    sections=[]
    add=sections.append
    add("<header><p class='over'>三维对准标记 · 水平截面验证</p><h1>怎样保住每个高度的边缘，同时减少交给光学求解器的顶点？</h1></header>")
    add("<h2>摘要</h2><p>同一硅条在靠近槽底和靠近顶部时，可以有完全不同的水平轮廓。我们从原始 VDATA 保留形成轮廓的材料占比，改到导出时才简化折线。在四份真实工艺文件的 164 个材料界面与高度组合中，未简化模型全部复现原截面的面积、连通区域和孔洞。两份裸硅在 0.5 nm 轮廓简化后，532 nm 对准读数的最大偏差分别是 0.00581 和 0.02564 nm。对共形双膜沿用同一容差，位置偏差达到 0.28565 nm，超过 0.1 nm 门槛。几何误差、对准信号和导出体积需要分别测量。</p>")
    add("<nav>"+'　'.join(a('#'+i,t) for i,t in [('cause','为什么会失真'),('method','怎样改'),('geometry','逐层实测'),('optics','衍射和计算量'),('edits','如何扫描'),('usage','操作方法')])+"</nav>")
    add("<h2 id='cause'>I. 同一条边在不同高度上是什么形状</h2><p>想象把硅条沿晶圆表面水平切开。刀在顶部时，看到三条独立的硅脊；刀逐渐下移后，硅脊会变宽，靠近沟底还可能有连桥、孔洞与局部浅坡。只记顶部线宽、平均侧壁角和沿条纹方向的少量起伏，就得靠这些数去推断每一刀的边界。上一版还拟合了独立的沟底高度场和有限端部，但可用的系数仍然会在不同区域之间分配。整体体积接近，依然可能在某个高度把一条长边画错。</p>")
    add("<p>我们固定强粗糙样品中间硅条右边的同一段，沿 Y 方向走 3 µm。图 1 的横坐标是沿条纹走过的位置，纵坐标是边缘在横向 X 上的位置。若两条线分开，意味着同一高度、同一个 Y，程序把硅与外界的分界放在不同的 X。槽底附近旧轮廓在这一段整体偏向一边；中段和近顶虽能跟随大弯，局部谷底的位置仍有偏差。</p>")
    add(fig("edges_at_three_heights.png","图 1　三幅图取自同一条硅边。绿线为原始体素的占比等值轮廓，橙色虚线为上一版紧凑模型，深色标点来自新模型的未简化边缘。左图采用更大的纵轴范围以容纳槽底附近的偏差，三幅图中的 Z 均保持固定。"))
    add("<h2 id='method'>II. 把原始形状、可调参数和交付给求解器的几何分开</h2><p>第一步是决定想保留的信息。一个边缘体素可以只有一部分是硅，文件提供的占比从 0 到 128 计数。新程序逐个原生 Z 层读取这些数。大片全硅、全空气或相同占比的单元可以只写一次数值并记录连续长度；相邻的相同平面共用一份记录。因此，保留全部原始高度并不等于存储一个庞大的浮点数组。</p>")
    add("<p>第二步是得到指定高度的轮廓。假设要在两个原生层中心的正中间切一刀，程序在相同的 X、Y 处先取两层占比的平均值，再用插值场取出 64/128 的边界；位于其他高度则按到两个中心的距离加权。等值平台与源参考共用同一套大于阈值的规则。孔洞可以闭合，两片硅也可以相连，程序无须给下一层的多边形逐个配上角点。对双膜分别记录硅、硅与氧化层之和、全部固体，导出时遵守材料优先顺序。</p>")
    add("<p>第三步才决定求解器要收多少点。导出 RCWA 时，对每个求解层的中面求出轮廓，在 XY 中按指定容差进行保拓扑的 Douglas–Peucker 折线简化。0.5 nm 控制折线删点；原体素边长和 RCWA 的 Z 层厚仍是独立设置。覆盖层导出同时检查累积区域嵌套。一个薄膜的两侧都发生移动时，还应核对实际膜区和光学结果。"+a("https://shapely.readthedocs.io/en/2.1.2/reference/shapely.simplify.html","[1] 折线简化定义")+"</p>")
    add("<h2 id='geometry'>III. 哪些高度改善，哪些省空间的方法会失效</h2><p>四份 VDATA 包括理想条纹、强粗糙硅、低粗糙硅和带平坦化双膜的样品。对每个测试高度直接读取原文件，以相同材料和阈值生成参照，再从独立保存的模型包切一次。全截面检查互不重合的面积和拓扑，在晶圆外框以内沿边每隔至多 20 nm 采一点，测它到另一条边最近的距离。双向都测，取两向 P95 的较大值。P95 表示沿轮廓约 95% 的采样点落在这个距离内；少数局部点可以更远。</p>")
    n=sum(r["boundary_status"]=="comparable" for r in full)
    add(f"<p>未简化模型在 {len(full)} 组上面积差均为零，连通区与孔洞数全部相同。{n} 组有可比较的内部边缘，P95 均为零；其余 {len(full)-n} 组双方均为整片材料或空截面。这个试验校验编码、插值和轮廓导出的可复现性。原始体素以内的连续工艺形状仍依赖所选的重建规则，实物上的亚纳米 LER 要用独立量测校准。</p>")
    data=[]
    for z in (227,235,240,250,350,490):
        p,q=extract(old,z),extract(stride,z)
        data.append((z,f"{float(p['p95_nm']):,.2f}","0",f"{float(q['p95_nm']):,.2f}",q["native_components"]+" / "+q["model_components"]))
    add(table("表 I　强粗糙样品的全截面比较",("高度 Z（nm）","上一版 P95（nm）","完整占比 P95（nm）","沿 Z 隔层保留 P95（nm）","连通区域数，原始 / 隔层"),data))
    add("<p>240 nm 最能说明选择的重要性。20 nm 体素沿 Z 隔层后，保留平面相距 40 nm，浅槽两侧的占比被跨层混合，三个区域连成了一个。再精确地画这一层的多边形也修不好已经失去的连接关系。换一种省空间方式，在这个样品上保留全部高度并量化占比，两种压缩包都约 102 kB，240 nm 的 P95 却分别为 6.12 nm 和 3090.90 nm。量化的误差也随高度变化。只看文件大小，无法决定几何是否可用。"+a("counts_check.json","等体积附近对照")+" · "+a("adaptive_check.json","按占比误差自适应保留 Z 平面")+"</p>")
    add("<p>为检验上面的 6.12 nm 是否代表整个浅槽，我们把 215–250 nm 之间的切面改为每隔 1 nm 检一次。占比量化包在 234 nm 的 P95 升至 176.90 nm，在 237 nm 还多出一个孔。完整占比包在这 36 个高度和 9 个上部对照高度全部重合。另一种按占比插值误差选择高度的方案，在这个样品上保留了 190–310 nm 间所有原始层中心，把包从 200,480 压到 150,426 字节，代价是上部 390 nm 截面 P95 达到 5.13 nm。"+a("counts8_floor_scan.json","槽底 1 nm 间隔密集扫描")+"</p>")
    add("<p>保住高度之后，再检验 XY 删点。在强粗糙硅的五个高度和低粗糙硅的三个高度上，用四种容差重复同一操作。表 II 的顶点减少量按八个截面总和计算。为捕捉窄尖角的偏差，另将线段递归细分，估计连续双向边缘距离的最大值，其上下界相差至多 0.005 nm。</p>")
    data=[]
    for tol in (.1,.5,2.,5.):
        chosen=[r for r in simple if float(r["tolerance_nm"])==tol]
        orig=sum(int(r["native_vertices"]) for r in chosen)
        vertices=sum(int(r["simplified_vertices"]) for r in chosen)
        data.append((tol,f"{vertices:,}",f"{100*(1-vertices/orig):.2f}%",f"{max(float(r['p95_nm']) for r in chosen):.3f}",f"{max(float(r['hausdorff_upper_nm']) for r in chosen):.3f}"))
    add(table("表 II　同一组截面在不同 XY 轮廓容差下的成本和误差",("容差（nm）","保留顶点","顶点减少","最差 P95（nm）","最大边缘距离上界（nm）"),data))
    add("<p>0.5 nm 档删除约 82% 的顶点，八个截面中最差 P95 为 0.376 nm。四档的连通区数和孔洞数都保住了。在 5 nm 档，实测的局部最大偏差超过 8.4 nm；要约束实际误差，就要测量最终轮廓。</p>")
    add("<h2 id='optics'>IV. 对准读数是否仍然可信</h2><p>轮廓更准之后，我们用实际 Lumerical 严格耦合波分析（RCWA）检查位置读数。每份样品都与它自己的原始 VDATA 工程成对比较。波长固定 532 nm，横向网格 256×448，K=217，入射、相位原点、材料和同一样品的 Z 层面完全相同。取 s 和 p 两种入射中较大的误差。位置由正负五阶复系数的相对相位换算；扫描曲线取 NA=0.6 光瞳内的各阶合束后，在同一扫描坐标上的最大差，以参考曲线峰值归一化。预设门槛分别为 0.1 nm 和 1%。"+a("https://optics.ansys.com/hc/en-us/articles/12959229278611-RCWA-Solver-Simulation-Object","[2] RCWA 分层与傅里叶波矢")+"</p>")
    data=[]
    labels={"strong20":"强粗糙裸硅","finish025_10":"低粗糙裸硅"}
    for case in ("strong20","finish025_10"):
        for r in (r for r in optics if r["case"]==case):
            data.append((labels[case],r["xy_tolerance_nm"],f"{r['export_silicon_vertices']:,}",f"{r['export_partition_bytes']/1e6:.3f}",f"{r['position_error_nm']:.5f}",f"{r['curve_error_pct']:.5f}%","通过" if r["passes"] else "超限"))
    for d in coated:
        data.append(("共形双膜",d["tolerance"],f"{d['vertices']:,}",f"{d['partition_bytes']/1e6:.3f}",
                     f"{metric(d,'position_error_nm'):.5f}",f"{metric(d,'curve_error_pct'):.5f}%","通过" if d["passes"] else "位置超限"))
    add(table("表 III　相同求解设置下的实际光学对照，MB 按十进制",("样品","容差（nm）","CAD 顶点","MAT（MB）","位置差（nm）","曲线差","判定"),data))
    failures=sum((r["native_components"],r["native_holes"])!=(r["model_components"],r["model_holes"]) for r in exc)
    add(f"<p>共形样品包含刻蚀硅、氧化硅和氮化硅。从相邻累积区作差后，0.5 nm 档的 {len(exc)} 个材料截面有 {failures} 个出现连通区或孔洞计数变化（忽略面积小于 0.0001 nm² 的碎片）。即便如此，对准位置仍偏了 0.286 nm。曲线误差只有 0.143%，单看曲线会漏掉这一项。这里不同样品的膜层和硅形貌均可能影响相位灵敏度，单凭这三例无法将原因归结为某种材料。</p>")
    if good:
        add(f"<p>收紧到 {good['tolerance']:g} nm 后，同一份共形样品的位置偏差为 {metric(good,'position_error_nm'):.5f} nm，曲线误差 {metric(good,'curve_error_pct'):.5f}%，通过两项门槛。这是本次实际验证通过的一档。两个通过工况之间的容差尚无连续扫描，门槛随其他膜厚、波长或目标阶变化时也须重新校验。</p>")
    add("<p>从复振幅可以定位误差进入了哪一步。对共形双膜，0.5 nm 简化使 s 偏振正负五阶的相对相位改变 1.122 毫弧度。按本超胞换算，每毫弧度约等于 0.25465 nm 的位置变化。于是即使整条强度扫描曲线看起来接近，位置仍会变化约 0.286 nm。"+a("optics/phase_sensitivity.json","正负五阶复振幅和相位差")+"</p>")
    add("<p>强粗糙裸硅用 0.5 nm 简化时，MAT 由 6.15 MB 降到 1.53 MB。单次从开始运行 RCWA 到结束的墙钟时间由原生 89.3 s 降到 64.2 s，求解内核由 52.0 s 降到 50.3 s。顶点数直接影响 CAD 数据量和几何处理。分层数和 K 决定的矩阵规模没有随着顶点数一起缩小。这组对照度量固定离散下由转换引入的差异，绝对电磁收敛仍需另外扫描 K 和 Z 分层。</p>")
    add("<h2 id='edits'>V. 保留真实边缘后，哪些参数还能扫描</h2><p>现在可以把这份样品作为基线，逐个高度读取每条可分离侧壁的位置 x(y)。沿 Y 用标准差 200 nm 的高斯核取得平滑边，再将实际边缘偏离这条平滑边的部分乘以给定系数。系数取 1 会重放原轮廓，取 0.5 会把原轮廓到这条固定平滑边的距离减半。另一参数可以让同一条纹的左、右边缘各移动半个指定线宽改变量。在槽底、近顶和端部的保护区，位移平滑衰减。对随侧壁起伏的共形膜，要改变硅与膜的相对形状还需单独的膜厚或沉积模型；当前独立侧壁编辑用于裸硅和编辑高度已被氧化物填满的条纹。</p>")
    add(f"<p>我们在强粗糙裸硅和填平双膜上，实际导出了残差系数为 0.5 的几何，并用独立的水平射线回读了 300、350 和 420 nm 的六条边。在强粗糙样品 350 nm 处，加宽 10 nm 后中央 16 µm 的线宽增量中位数为 {short['measured_width_delta_median_nm']:.3f} nm。半倍率实验中，若对新边缘重新做平滑再算短尺度 RMS，六边从 {min(short['native_short_rms_nm']):.2f}–{max(short['native_short_rms_nm']):.2f} nm 变为 {min(short['edited_short_rms_nm']):.2f}–{max(short['edited_short_rms_nm']):.2f} nm。重新估计基线会改变残差的定义，因此需要以同一量测算法核对目标 RMS。图 2 展示了一条边在两种工况中的实际坐标。这组编辑检验的是几何，实验未比较它与第二次真实工艺后的晶圆。</p>")
    add(fig("edited_edge.png","图 2　Z=350 nm，强粗糙样品中间条的左侧壁。橙线在绿线和点线之间，表示将相对于固定平滑边的位移乘以 0.5。"))
    add("<h2 id='usage'>如何用已有程序重做</h2><p>在项目目录打开 PowerShell。第一条命令只运行一次，将原始 VDATA 保存成可离线读取的占比包。第二条在你输入的高度导出以 µm 为坐标的二维多边形。第三条生成 RCWA 可读的分层材料和导入脚本，加上 <code>--solve</code> 会实际求解。示例使用新的输出目录。</p>")
    add("""<pre>$py = 'D:/CoventorProjects/VDATA_Standalone_Validation/.venv/Scripts/python.exe'
Set-Location 'D:/CoventorProjects/AH53_Parametric_Mark'
$src = '../AH53_Si_300nm_Nonideal/AH53_Si_300nm_Nonideal.vdata'
&amp; $py horizontal_model.py fit $src demo_edges
&amp; $py horizontal_model.py slice demo_edges/horizontal.json edge_240.json --z-nm 240
&amp; $py horizontal_model.py generate demo_edges/horizontal.json demo_rcwa --simplify-nm 0.5 --solve
&amp; $py horizontal_model.py generate demo_edges/horizontal.json demo_half --ler-scale 0.5</pre>""")
    add("<p>需要其他 Z 层厚时在 generate 命令追加 <code>--step-nm</code>；做光学精度对照时，两份工程应使用完全相同的层面。数据包压缩选项 <code>--max-error-counts</code> 和 <code>--count-step</code> 的单位是 0–128 占比计数，缩小体积时另做轮廓和光学复验。保留默认占比包后，可反复改变导出容差和所取高度。</p>")
    add("<h2>数据与程序</h2><p>"+' · '.join(a(p,t) for p,t in [
        ("plane_metrics.csv","逐高度几何比较"),("metric_summary.csv","按样品汇总"),("simplification.csv","32 次 XY 删点"),
        ("coating_check.csv","共形膜材料截面"),("optics/summary.json","裸硅 RCWA 原始指标"),
        ("wall_edits.json","侧壁编辑回读"),("packages/strong/horizontal.json","强粗糙模型包说明"),
        ("generated/planar_half/import_stack.lsf","带填平双膜的侧壁编辑示例"),("../horizontal_model.py","转换及导出程序"),
        ("../edge_profiles.py","占比编码与截面提取"),("benchmark.py","几何测量程序"),("../report_textbook.html","上一版跨样品报告")])+"</p>")
    add("<p>"+" · ".join(a("optics/conformal10/"+f"xy_{d['tolerance']:g}nm".replace(".","p")+"/comparison.json",f"共形膜 {d['tolerance']:g} nm 光学实算") for d in coated)+"</p>")
    html='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>不同高度的边缘如何保真</title><style>
*{box-sizing:border-box}body{margin:0;color:#183331;background:#f4f6f3;font:16px/1.85 "Microsoft YaHei",sans-serif}main{max-width:1120px;background:#fff;margin:auto;padding:48px 5% 80px}h1,h2{line-height:1.35}h1{font-size:clamp(28px,4.3vw,45px);max-width:23em}h2{font-size:25px;margin-top:2em;border-bottom:1px solid #d3dfd9;padding-bottom:.4em}nav{display:flex;flex-wrap:wrap;gap:1em}.over,a{color:#116b5a}p{max-width:69em}a{text-underline-offset:3px}figure{margin:1.25em 0}img{max-width:100%;height:auto}figcaption,caption{font-size:14px}figcaption{color:#495f59}caption{text-align:left;font-weight:bold;padding:8px 0}.scroll,pre{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}th{background:#eaf4ee}td,th{padding:.4em .75em;border-bottom:1px solid #dce8df;text-align:right}td:first-child,th:first-child{text-align:left}pre{background:#eef4ef;padding:1em;font:14px/1.7 Consolas,monospace}@media(max-width:650px){main{padding:25px 15px 60px}}
</style></head><body><main>'''+''.join(sections)+'</main></body></html>'
    (HERE/"report.html").write_text(html,encoding="utf8")


if __name__=="__main__":
    build()
