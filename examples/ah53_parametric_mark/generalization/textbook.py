"""Render the Chinese cross-wafer validation report from completed tests."""

import csv
from html import escape
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII")
NAMES = {
    "ideal20": "理想三条，20 nm",
    "smooth20": "关闭胶噪声，20 nm",
    "low25_10": "低粗糙度，末刻比 0.25，10 nm",
    "finish025_10": "低粗糙度，末刻比 0.25，10 nm",
    "low75_10": "低粗糙度，末刻比 0.75，10 nm",
    "low75_20": "低粗糙度，末刻比 0.75，20 nm",
    "rough20": "强粗糙度及非理想刻蚀，20 nm",
    "strong20": "强粗糙度及非理想刻蚀，20 nm",
    "wide20": "四组共 12 条，72 × 28 µm",
    "wide_12_stripes": "四组共 12 条，72 × 28 µm",
    "planar_anchor": "起伏平坦化双膜",
    "planar_flat": "平坦化双膜对照",
    "planar_varied": "起伏平坦化双膜",
    "planar_control": "平坦化双膜对照",
    "conformal": "共形双膜",
    "conformal10": "共形双膜",
    "conformal_varied": "共形双膜起伏组",
    "conformal_control": "共形双膜对照",
    "native40_30": "共形 40 nm 氧化层及 30 nm 氮化层工艺",
    "local_recess": "含局部凹陷的氧化层与顶膜",
    "native40_local15_30": "含局部凹陷的氧化层与顶膜",
    "irregular": "不规则合成数据",
    "irregular_synthetic": "不规则合成数据",
    "thermal_oxide_coupon": "热氧化硅单膜垫片",
    "thermal_oxide_nitride_coupon": "热氧化硅与氮化硅垫片",
    "sloped_coupon": "倾斜多材料垫片",
}
STAGES = {"before": "旧版紧凑", "after": "优化后紧凑", "x_translation_62p5nm": "保留截面，X 平移 62.5 nm"}


def rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def read(path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def name(key):
    return NAMES.get(key, key)


def f(value, precision=3):
    if value in (None, ""):
        return "—"
    n = float(value)
    if n and abs(n) < 10**(-precision):
        return f"{n:.2e}"
    return f"{n:.{precision}f}"


def difference(a, b, digits=3):
    return f(a, digits) + " → " + f(b, digits)


def file_link(path, label):
    """Use links relative to the report when the evidence is in this project."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        return ""
    href = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_uri()
    return f'<a href="{escape(href, quote=True)}">{escape(label)}</a>'


def external(url, label):
    return f'<a href="{escape(url, quote=True)}">{escape(label)}</a>'


class Document:
    def __init__(self):
        self.parts = []
        self.tables = 0
        self.figures = 0

    def html(self, content):
        self.parts.append(content)

    def p(self, content):
        self.html("<p>" + content + "</p>")

    def h2(self, content, anchor):
        self.html(f'<h2 id="{anchor}">{content}</h2>')

    def h3(self, content):
        self.html(f"<h3>{content}</h3>")

    def table(self, title, heads, data, note="", *, label=None):
        if label is None:
            self.tables += 1
            label = ROMAN[self.tables-1]
        caption = f"表 {label}　{title}"
        columns = "".join(f'<th scope="col">{escape(cell)}</th>' for cell in heads)
        body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in data)
        self.html(f'<div class="scroll"><table><caption>{caption}</caption><thead><tr>{columns}</tr></thead>'
                  f'<tbody>{body}</tbody></table></div>')
        if note:
            self.html(f'<p class="table-note">{note}</p>')

    def figure(self, path, caption):
        path = ROOT / path
        if not path.is_file():
            return
        self.figures += 1
        rel = path.relative_to(ROOT).as_posix()
        self.html(f'<figure><img src="{rel}" alt="{escape(caption,quote=True)}">'
                  f'<figcaption>图 {self.figures}　{caption}</figcaption></figure>')

    def equation(self, expression, number):
        self.html(f'<div class="equation"><span>{expression}</span><span>({number})</span></div>')


def metrics(data, key):
    return max((r[key] for r in data if r.get(key) is not None), default=None)


def optical_runs():
    out = []
    for path in sorted((HERE/"rcwa").rglob("comparison.json")):
        data = read(path)
        if not data or not data.get("rows"):
            continue
        ref, test = (read(Path(data[k])) for k in ("reference", "candidate"))
        if not all(r and r.get("status")=="completed" for r in (ref,test)):
            continue
        case,stage = path.relative_to(HERE/"rcwa").parts[:2]
        out.append((case,stage,path,data,test))
    return out


def native_runs():
    runs = []
    for path in sorted((HERE/"rcwa").glob("*/original/runs/*/*/report.json")):
        data = read(path)
        if data and data.get("status") == "completed":
            case = path.relative_to(HERE/"rcwa").parts[0]
            runs.append((case,path,data))
    return runs


def outcome(row):
    if not row:
        return "—"
    if row.get("status")=="completed":
        return "已量测"
    if row.get("status")=="failed":
        return "紧凑路径失败"
    return "—"


def join_links(*links):
    return " · ".join(item for item in links if item)


def film_decision(value):
    return {"compact": "可用紧凑膜", "exact_required": "保留材料截面", "failure": "失败"}.get(value,value or "—")


def write():
    geom = rows(HERE/"geometry_matrix.csv")
    films = rows(HERE/"film_matrix.csv")
    traces = optical_runs()
    native = native_runs()
    shape = {(r["case"],r["stage"]):r for r in geom}
    geom_cases = list(dict.fromkeys(r["case"] for r in geom))
    actual_trials = {r["source_sha256"] for r in geom
                     if r.get("source_sha256") and r.get("provenance")=="Coventor export"
                     and r.get("status") in ("completed","failed")}
    distinct = f"{len(actual_trials)} 份不同的 Coventor 标记导出" if actual_trials else "多份 Coventor 标记导出"
    film_pass = sum(row["new_film_model"]=="compact" for row in films)
    film_keep = sum(row["new_film_model"]=="exact_required" for row in films)
    hybrid=read(ROOT/"film_section_area/optics.json",{})
    original_error=metrics(hybrid.get("film_effect",[]),"curve_error_pct")
    prior_sentence=(f"此前原硅加参数膜的平坦化双膜算例，在实算 K=217 下的膜差分最大曲线误差为 {f(original_error,3)}%。"
                    if original_error is not None else "")
    s0 = shape.get(("rough20","before"),{})
    s1 = shape.get(("rough20","after"),{})
    point_count = len(traces)
    compact_trials = [(case, stage, data) for case, stage, _, data, _ in traces
                      if stage in ("before","after")]
    compact_failures = sum(not data.get("passes") for _, _, data in compact_trials)
    compact_clause = (f"其中紧凑方案 {len(compact_trials)} 组，{compact_failures} 组超出对准门槛。"
                      if compact_trials else "")
    strong_runs={stage:data for case,stage,data in compact_trials if case=="strong20"}
    strong_sentence=""
    if {"before","after"}<=strong_runs.keys():
        a,b=(metrics(strong_runs[k]["rows"],"position_error_nm") for k in ("before","after"))
        strong_sentence=f"强粗糙样品的位置偏差由 {f(a,2)} nm 降至 {f(b,2)} nm。"
    d = Document()
    d.html('<header><div class="kicker">研究与验证报告</div>'
           '<h1>Coventor 三维对准标记的参数化可迁移性</h1>'
           '<div class="subtitle">独立晶圆、材料界面与衍射读数的对照</div></header>')
    if (ROOT/"horizontal_edges/report.html").is_file():
        d.p('<a href="horizontal_edges/report.html">后续实验 · 不同高度的边缘如何保真</a>。'
            '同一位置的逐层叠图、可编辑侧壁以及裸硅和共形双膜的 RCWA 实测。')
    d.h2("摘要","abstract")
    d.p(f"本研究检验从 Coventor 体素导出得到的紧凑参数模型，能否用于粗糙度、刻蚀形貌和膜层不同的三维对准标记。"
        f"我们按相同体素坐标比较旧版和优化后的几何，对 {distinct} 检查拟合或拒绝结果，"
        f"并单独检验 {len(films)} 份有膜导出的界面表达。光学部分采用三维严格耦合波分析（RCWA），"
        f"以相同离散和相位参考比较已完成的 {point_count} 组配对。{compact_clause}{strong_sentence}"
        f"薄膜筛查识别出 {film_pass} 份适合紧凑高度表达的导出及 {film_keep} 份需要保留材料截面的导出。"
        f"{prior_sentence} 可导出几何与达到对准误差门槛是两项独立证据。复杂结构可保留采样截面，紧凑近似的光学精度仍须逐结构、逐用途核验。")
    d.html('<nav aria-label="章节"><a href="#intro">引言</a><a href="#method">模型与方法</a><a href="#results">结果</a>'
           '<a href="#discussion">讨论</a><a href="#conclusion">结论</a><a href="#appendix">复现与数据</a></nav>')

    d.h2("I. 引言","intro")
    d.p("对准标记中的线宽、侧壁和膜厚会随工艺改变。若每个几何变型都从工艺仿真开始，"
        "参数扫描的成本会随工况数增长。把一份体素表示为可编辑几何可以减少重复建模，"
        "但模型必须先说明怎样保留一个具体样品的形状。对周期性超胞，RCWA 又会把厚度方向离散成水平层，"
        "并只保留有限数目的横向傅里叶波矢，这两项数值设置会改变光学结果。[1]")
    d.p("前期平坦化双膜分析提供了一个训练晶圆及其 RCWA 参照。它同时显示，即使几何拟合的数值很小，"
        "微弱的膜差分信号仍可能被放大。这里把问题扩展到独立晶圆。先问程序能否识别并重建其几何，"
        "再问实际光学误差。两项判断针对不同需求，前者决定能否扫参，后者决定某次扫参能否作为对准精度依据。[2]")

    d.h2("II. 模型与方法","method")
    d.h3("A. 样品来源、单位与对照")
    d.p("原生输入使用已有 Coventor 导出。标记组覆盖理想三条、关闭胶噪声的工艺样品、"
        "低粗糙度的不同末刻横纵比和原生网格、强粗糙度与非理想刻蚀，以及较宽视场的 12 条结构。"
        "有膜组覆盖平坦化双膜、共形双膜、局部凹陷、热氧化硅垫片与倾斜多材料样品。"
        "两组有重叠的输入，份数各自统计。一个不规则合成 VDATA 用于边界测试。"
        "光刻胶的输入 RMS 与最终硅边缘 RMS 是两个量，后者从体素中重新测量。"
        "表 I 给出输入和原生栅距，体素文件、哈希和配置列于附录。")
    if geom_cases:
        d.table("三维标记重建样品与来源", ["样品","来源","体素边长 nm","旧版","优化后"],
                [tuple((name(c), "合成" if c=="irregular" else "Coventor",
                        f((shape.get((c,"after")) or shape.get((c,"before")) or {}).get("voxel_nm"),0),
                        outcome(shape.get((c,"before"))),outcome(shape.get((c,"after")))))
                 for c in geom_cases])
    d.h3("B. 两种几何表达及误差量")
    d.p("紧凑路线从原体素识别有限长度的硅条。它对不同高度的两侧边缘、端部与沟底分别拟合，"
        "保存可直接修改的尺寸和少量形貌系数。优化版从输入提取条数和位置。"
        "对覆盖膜，先查每根 XY 柱中的界面穿越，单值且有序的覆盖层才拟合为膜面高度场。"
        "筛查中的 0.25 nm 是膜面几何拟合指标。")
    d.p("自动识别后，若布局与三条 AH53 模板相近，程序保留原拟合方法和自动拟合两种候选。"
        "在共同的 23 个高度，用抽样格点处的硅占据状态做比较，并排除两套候选预留的 Y 区段。"
        "总分由全高度和上部三分之二的误差均值相加。分数较低的一种进入后续验证。"
        "这个选择可以保住原方法在低粗糙度样品上的表现，光学结果在选择后独立计算。")
    d.p("保留截面路线用每层中点处的原生材料累计占比提取 0.5 轮廓，保存各材料的轮廓及其内外关系，"
        "随后重放到 Lumerical。Z 向插值、轮廓插值和层中点选择都是这一表示的一部分。"
        "它允许共同平移材料，厚度方向缩放以及在裸硅条件下偏移边缘。"
        "形状参数的扫描能力与紧凑模型有所不同。轮廓切层的局部形状以 VDATA 重建为基准。")
    d.p("几何量测对照使用输入的物理坐标和同一 XY 位置。设第 <i>j</i> 个体素体积为 <i>V</i><sub>j</sub>，"
        "原生与拟合的硅占比分别为 <i>q</i><sub>j</sub> 和 <i>q̂</i><sub>j</sub>。"
        "式 (1) 对双方相差的体素占比取绝对值并积分，归一化时用输入的总硅体积。"
        "表内快速矩阵采用 Z 中点面积抽样。近顶长边粗糙度为沿边界去线性趋势后的横向 RMS，"
        "与同位置原边的误差 RMS 分别记录。轮廓 P95 汇总两个方向的水平截面边界距离。")
    d.equation("E<sub>Si</sub> = Σ<sub>j</sub> V<sub>j</sub> |q̂<sub>j</sub> − q<sub>j</sub>|",1)
    d.h3("C. 成对 RCWA 条件与验收")
    d.p("光学比较在同一物理超胞、同一材料模型和同一相位原点下运行。"
        "本轮新对照使用 532 nm、圆形 K=217、256 × 448 横向网格，分别读取 s、p 偏振。"
        "每组原件与拟合件共用按该样品生成的 Z 分层，具体界面写入原始报告。"
        "采用 NA=0.6 接收模型中两种对称衍射阶构成的暗口扫描曲线，比较时使用共同坐标。"
        "总反射率和 ±5 阶复振幅随同输出。[3]")
    d.p("在轴上目标衍射阶，<i>C</i> 为 +5 与 −5 同偏振反射复振幅的共轭乘积。"
        "式 (2) 用拟合件与原件的相对相位求位置偏差，其中 <i>L</i><sub>x</sub> 与结果同单位，<i>n</i>=5。"
        "扫描曲线误差为共同坐标上最大强度差除以参考曲线峰值。"
        "若比较膜的差分效应，则将强度曲线换成各自的“起伏膜减平膜”曲线，分母换成原件差分峰值。"
        "验收要求两种偏振的等效位置偏差均不超过 0.1 nm，且曲线误差各不超过 1%。")
    d.equation("Δx = L<sub>x</sub> arg(C<sub>fit</sub>C<sub>ref</sub><sup>*</sup>) / (4πn)",2)

    d.h2("III. 结果","results")
    d.h3("A. 紧凑硅模型能从多少种输入重建条纹")
    d.p("先从条纹几何判断模型能否用于新样品。旧版使用相同样品的名义版图先验，优化版尝试自动识别条纹。"
        "两个版本均使用同一输入体素，密集非理想形状通过真实截面而不是单独的输入粗糙度数字进行检验。"
        "宽样品的旧版对照手动提供 12 条布局，因此该组主要检验自动识别，不能用来主张旧版几何表示装不下 12 条。")
    wide=HERE/"wide_default_probe/legacy_default.json"
    if wide.is_file():
        d.p("另按默认操作把 72 µm 宽的输入直接交给旧版。程序虽然报生成成功，Z=490 nm 却只输出 3 根条纹，"
            "而原晶圆有 12 根，两者的硅截面对称差面积约 288.0 µm²。更新后的默认入口识别出 12 根。 "
            +file_link(wide,"宽版默认操作对照"))
    if s0.get("top_edge_error_rms_max_nm"):
        summary=(f"强粗糙度样品的原边 RMS 为 {f(s0.get('native_top_ler_min_nm'),2)}–"
                 f"{f(s0.get('native_top_ler_max_nm'),2)} nm，旧版近顶逐边位置 RMS 的最大值为 "
                 f"{f(s0.get('top_edge_error_rms_max_nm'),2)} nm。")
        if s1.get("top_edge_error_rms_max_nm"):
            summary+=(f"优化后该项为 {f(s1.get('top_edge_error_rms_max_nm'),2)} nm，"
                      f"近顶水平轮廓距离 P95 从 {f(s0.get('top_contour_p95_nm'),2)} nm 变为 "
                      f"{f(s1.get('top_contour_p95_nm'),2)} nm。")
        elif s1.get("status")=="failed":
            summary+="当前紧凑尝试的失败信息和回退证据保存在附录。"
        d.p(summary+" 这些量同时列于表 II，即使拟合 RMS 接近，也仍可从逐点误差检查是否保留了起伏的位置。")
    d.p("首轮自动拟合在强粗糙样品的 Z=210 nm 截面出现自交。回看端部量测发现，靠近侧边的射线会提前穿出起伏侧壁，"
        "从而把侧壁交点记成硅条端点。修正后，程序用持续穿过硅条内部的射线确定两端，并以实际端位连接侧壁。"
        "因此生成已经恢复，近顶误差仍需结合具体测量量判断。保留首轮失败记录可复核这次修改的原因。 "
        +file_link(HERE/"geometry_matrix/after/rough20/before_v2.json","首轮自交记录"))
    if geom_cases:
        def geom_result(c):
            a,b = (shape.get((c,t),{}) for t in ("before","after"))
            return (name(c), f(b.get("edge_z_nm"),1),
                    difference(a.get("top_edge_error_rms_max_nm"), b.get("top_edge_error_rms_max_nm"),2),
                    difference(a.get("top_contour_p95_nm"),b.get("top_contour_p95_nm"),2),
                    difference(a.get("trench_height_p95_nm"),b.get("trench_height_p95_nm"),2),
                    difference(a.get("silicon_wrong_volume_percent"),b.get("silicon_wrong_volume_percent"),3))
        d.table("同一输入上旧版到优化版的几何量", ["样品","优化版近顶 Z（nm）","近顶边误差 RMS 最大（nm）",
                "近顶轮廓 P95（nm）","沟底等效高度 P95（nm）","硅占比积分误差（%）"],
                [geom_result(c) for c in geom_cases],
                "箭头左侧是旧版，右侧是优化版。近顶 Z 若不一致，以逐工况量测 JSON 为准。"
                "百分比包含底部硅体积，因此同时查看更敏感的局部边缘及沟底数据。")
    if (HERE/"figures/geometry_comparison.png").is_file():
        d.p(f"图 {d.figures+1} 在同一个强粗糙度样品上显示两段高度的信息。"
            "近顶长边放大后可以判断两条曲线是否在同一 Y 位置起伏，"
            "浅沟底面板则用来找出哪一段水平轮廓仍对拟合敏感。")
        d.figure("generalization/figures/geometry_comparison.png",
                 "强粗糙度 20 nm 晶圆的原体素 0.5 轮廓、旧版和优化版 512 档轮廓。"
                 "（a）Z=490 nm 近顶截面。（b）同一截面的局部长边。（c）Z=240 nm 的浅沟底水平截面。")
    d.p(join_links(file_link(HERE/"geometry_matrix.csv","几何矩阵 CSV"),file_link(HERE/"geometry_matrix.json","逐工况几何结果")))

    d.h3("B. 薄膜几何的支持范围由界面形状决定")
    d.p("再改变膜层类型，检查材料映射、覆盖关系与留出区域的重建误差。"
        "每份输入的氧化物与其上材料按细胞占比检查，几何覆盖关系由完整列统计，"
        "拟合的外推测试使用从拟合中留出的 Y 区段。表 III 用每份文件自己的列数和膜拓扑作参照。")
    if films:
        bad = [int(x["oxide_nonmonotone"]) for x in films if x["new_film_model"]=="exact_required"
               and x.get("oxide_nonmonotone") and int(x["oxide_nonmonotone"])>0]
        d.p(f"优化后的材料识别和柱筛查为 {film_pass} 件生成紧凑膜模型，"
            f"为 {film_keep} 件给出保留截面的处理路径。"
            +(f"带明显非单调柱的全域样品有 {min(bad):,}–{max(bad):,} 根氧化物累计占比非单调列。"
              if bad else "")
            +"逐层共用同一材料界面的表示可以处理这些结构。材料或横向高度分布超出训练输入时，不能由平坦膜拟合精度外推对准精度。")
        d.table("薄膜自动筛查及留出区误差", ["样品","旧模型","优化模型","氧化占比非单调柱","氧化面低于硅顶柱",
                "留出区最差 RMS（nm）"],
                [(name(x["sample"]),film_decision(x.get("old_film_model")),film_decision(x.get("new_film_model")),
                  x.get("oxide_nonmonotone") or "—",x.get("shell_below_silicon_columns") or "—",
                  f(x.get("worst_heldout_RMS_nm"),4)) for x in films],
                "垫片验证材料入口和膜面拟合。整件对准标记的 RCWA 证据见下节。")
    if (HERE/"figures/coating_cross_sections.png").is_file():
        d.p(f"图 {d.figures+1} 用两份原生晶圆的中央截面对比界面拓扑。"
            "左侧连续膜横跨已填沟的表面。右侧膜沿硅条侧壁包覆，外表面可低于最上方的硅顶，"
            "这正是旧版单值平坦化几何放不下的结构。")
        d.figure("generalization/figures/coating_cross_sections.png",
                 "两个原生 10 nm 体素晶圆中央 XZ 截面的占优材料。"
                 "（a）填平沟槽后的平坦化双膜起伏件。（b）同一类刻蚀硅标记上的共形双膜起伏件。"
                 "蓝、绿、黄和浅灰分别为硅、SiO₂、Si₃N₄ 和空气。")
    d.p(join_links(file_link(HERE/"film_matrix.csv","有膜样品对照与诊断"),file_link(HERE/"film_probe_after.json","优化后薄膜原始数据")))

    d.h3("C. 相同求解设置下的光学差分")
    d.p("对于完成原件和拟合件求解的样品，把两条暗口扫描曲线放在同一个 X 坐标比较。"
        "紧凑拟合的期望位移为零。纯 X 平移对照用采样跨度 62.5 nm 移动强粗糙度样品，"
        "根据本项目相位约定，扫描读数应移动 −62.5 nm。比较时按已知位移变换原件曲线。"
        "这个对照检验坐标、材料与相位链路，其他尺寸的变动属于独立工况。")
    if traces:
        shifted=[(case,a) for case,stage,_,a,_ in traces if stage.startswith("x_translation")]
        if shifted:
            tests="，".join(f"{name(case)}的位置误差为 {f(metrics(a['rows'],'position_error_nm'),6)} nm、"
                           f"曲线误差为 {f(metrics(a['rows'],'curve_error_pct'),5)}%" for case,a in shifted)
            d.p(f"平移对照中，{tests}。各紧凑样品与它自身原件的结果一起列在表 IV。")
        if compact_trials:
            measurements = []
            for case,stage,data in compact_trials:
                pos = metrics(data["rows"],"position_error_nm")
                curve = metrics(data["rows"],"curve_error_pct")
                if pos is not None and curve is not None:
                    measurements.append(f"{name(case)}的{STAGES[stage]}误差为 {f(pos,3)} nm 和 {f(curve,3)}%")
            if measurements:
                d.p("紧凑方案的误差随输入形状变化。"+"，".join(measurements)
                    +"。只有两个指标同时落在预设范围内，才视为通过这次同设置对照。")
        d.table("完成的同设置 RCWA 配对，均取 s、p 中较大误差",
                ["样品","对照","K","Z 界面数","位置误差（nm）","曲线误差（%）","双门槛","数据"],
                [(name(case),STAGES.get(stage,stage),str(data["K"]),str(data["z_interfaces"]),
                  f(metrics(data["rows"],"position_error_nm"),4),f(metrics(data["rows"],"curve_error_pct"),4),
                  "通过" if data.get("passes") else "超出",file_link(path,"配对结果"))
                 for case,stage,path,data,_ in traces])
    if (HERE/"figures/rcwa_comparison.png").is_file():
        d.p(f"图 {d.figures+1} 只比较紧凑拟合与原件的两项误差，用虚线显示门槛。"
            "同一输入的两项误差均在虚线所示的上限以内才通过。平移对照另列于表 IV。")
        d.figure("generalization/figures/rcwa_comparison.png",
                 "同样品原件与紧凑重建的配对 RCWA 误差，横条为两偏振中较大值。"
                 "（a）轴向 ±5 阶换算的等效位置偏差，虚线为 0.1 nm。"
                 "（b）固定原点扫描曲线的归一化最大误差，虚线为 1%。每对样品使用各自相同的膜和材料设置。")
    if native:
        d.p("例如共形膜的保留截面可以送入求解器。表 A1 列出完成的原生基准；"
            "仅一件原生求解表示几何入口和求解正常，对照精度使用表 IV 中的配对结果检查。")
    if original_error is not None:
        d.p(f"此前平坦化样品的参数膜表面即使仅有很小的几何高度误差，"
            f"差分曲线仍需用膜截面覆盖面积校正才能在同设置下降到 {f(original_error,3)}%。"
            "这个已完成案例使用同一原硅，用来补充本轮独立样品的比较，不纳入表 IV 的新工况。 "
            +file_link(ROOT/"film_section_area/optics.json","平坦化双膜差分的原始数据"))

    d.h2("IV. 讨论","discussion")
    d.h3("A. 几何拟合和光学验证给出的不同信息")
    d.p("RMS 表示起伏强度。两个样品即使有相同的 RMS，也可能在不同位置出现峰谷，"
        "而衍射复振幅依赖这些位置关系。因此判断粗糙度参数能否用于光学，要同时看逐位置误差与目标衍射阶的相位。"
        "同理，较大的浅沟水平轮廓差可以来自平缓高度范围内的等高线变化，应与沟底等效高度及 RCWA 结果一起解读。"
        "不同模型误差不必随系数数目单调下降。")
    d.h3("B. 何时选择紧凑参数，何时保留轮廓")
    d.p("带闭合长条且上覆膜可表示为单值的样品，紧凑参数能支持宽度、间距、长度、侧壁以及膜层扫参。"
        "对强起伏、共形膜、局部凹陷或非条纹图案，可以保留原生分层轮廓来避免把界面挤成简单函数。"
        "保留轮廓需要保存更多数据，可用的几何编辑按输入拓扑和边界条件受限。"
        "测试中不存在固体硅下半空间的合成样品可以输出几何，本 RCWA 配置只适用于满足其基底条件的工况。")
    d.h3("C. 适用边界")
    d.p("本报告的基准是从原网格恢复的层状几何。横向和垂直体素精度、层距、K、光学材料拟合与实际测量各自会影响结果。"
        "固定设置得到的配对验证可用于判断这次转换造成的变化，实际项目的定量读数还需要针对样品核查 K 和 Z 收敛。"
        "同一个几何拟合程序在多份已有晶圆上重建成功，支持它迁移到受测形状族。"
        "直接改变输入工艺配方所对应的实际三维演变，还需要独立工艺输出与几何旋钮对照。")

    d.h2("V. 结论","conclusion")
    d.p("不同 Coventor 导出可以通过共同的材料读取和检查入口，能否压成相同的紧凑参数模型由条纹和膜层拓扑决定。"
        "本轮用独立样品验证了自动识别和失败分流。满足光学验收的紧凑模型可以按已验证的离散与用途进行扫描。"
        +(f"已经完成的紧凑光学配对中有 {compact_failures} 组超限，"
          "说明可成功生成几何的模型仍可能不适合亚纳米对准读数。" if compact_failures else "")
        +
        "对于超出紧凑模型验收的工况，保留分层材料轮廓可继续做已验证的几何编辑和原生求解。"
        "实际对准数据以同设置的配对表和作为基准的原体素文件为准。")

    d.h2("数据可用性","data")
    d.p("数据、模型、原生 Lumerical 结果和测试脚本保存在同一项目目录。"
        "几何矩阵标注了原始 VDATA 的路径及 SHA-256，光学比较 JSON 指向每组原件和重建件的 Lumerical 报告。"
        "报告由同一目录中的脚本读取完成结果生成。下列链接用于定位原始证据。")
    d.p(join_links(file_link(HERE/"geometry_matrix.csv","几何总表"),file_link(HERE/"film_matrix.csv","薄膜总表"),
                   file_link(HERE/"rcwa_matrix.py","RCWA 配对程序"),file_link(HERE/"textbook.py","报告生成器")))
    d.h2("附录 A. 全体测试、失败提示与复现命令","appendix")
    d.h3("A.1 完成的原生 RCWA 与计算代价")
    if native:
        d.table("完成的原生几何求解，时间与内存为本机记录",["样品","界面数","K","内核（s）","端到端（s）",
                "进程树峰值（GB）","证据"],
                [(name(case),str(len(data["interfaces_um"])),f(data.get("num_k"),0),
                  f(data.get("simulation_run_time"),2),f(data.get("elapsed_supervised_s"),2),
                  f(data["tree_peak_private_B"]/1e9,2) if data.get("tree_peak_private_B") else "—",
                  file_link(path,"完整运行报告")) for case,path,data in native],
                "端到端取监督程序记录的 elapsed_supervised_s。进程峰值按 10⁹ 字节换算为 GB。",label="A1")
    d.h3("A.2 紧凑失败与保留轮廓的输出")
    failures=[r for r in geom if r.get("status")=="failed"]
    if failures:
        d.table("几何测试中记录的紧凑失败",["样品","版本","失败环节","具体信息"],
                [(name(row["case"]),STAGES.get(row["stage"],row["stage"]),escape(row.get("failed_step","")),
                  f'<span class="long">{escape(row.get("error",""))}</span>') for row in failures],label="A2")
    retained = {}
    for path in sorted(HERE.glob("retained_challenge/*/geometry/manifest.json")):
        model=path.parent.parent/"package/retained.json"
        package=read(model)
        if package:
            retained[path.parent.parent.name] = (path, model, package)
    if retained:
        d.table("保留轮廓路线的几何输出检查",["样品","轮廓包（MB）","固体硅下半空间","导出文件"],
                [(name(case),f(package["file_bytes"]/1e6),{"True":"有","False":"无"}.get(
                    str(package.get("silicon_substrate_for_rcwa")),"见原始记录"),
                  join_links(file_link(model,"输入与轮廓清单"),file_link(path,"几何清单")))
                 for case,(path,model,package) in retained.items()],label="A3")
    cadence=read(HERE/"retained_geometry_check.json",[])
    if cadence:
        largest=metrics(cadence,"max_symmetric_diff_um2")
        d.p(f"另外从导出的 MAT 重新组装每层有效多边形，与保存的轮廓独立求面积差。"
            f"已读入 {len(cadence)} 份检查，逐层对称差面积的最大值为 {f(largest,6)} µm²。"
            "平移工况用规定平移后的原轮廓作为参照。")
    d.p(join_links(file_link(HERE/"retained_challenge/status.json","回退检查记录"),
                   file_link(HERE/"retained_geometry_check.json","MAT 几何独立复核"),
                   file_link(HERE/"film_probe_before.json","原版薄膜诊断"),file_link(HERE/"film_harmonics_control.json","受控合成薄膜试验")))
    d.h3("A.3 在同一工作站复跑")
    d.p("以下命令从项目目录启动，先建立模型，再生成新几何或运行成对检验。"
        "替换引号中的输入路径和输出目录即可运行其他晶圆。首次转入保留截面的样品应先查看材料映射、下半空间和分层清单。"
        "根据命令选择的流程调用已安装的 Lumerical。")
    d.html('''<pre><code>$markPython = 'D:/CoventorProjects/VDATA_Standalone_Validation/.venv/Scripts/python.exe'
&amp; $markPython mark_model.py fit 'D:/路径/样品.vdata' compact_out
&amp; $markPython mark_model.py generate compact_out/model.json generated --budget 512
&amp; $markPython retained.py fit 'D:/路径/样品.vdata' retained_out
&amp; $markPython retained.py generate retained_out/retained.json generated_retained --shift-nm 62.5
&amp; $markPython generalization/geometry_matrix.py after
&amp; $markPython generalization/textbook.py</code></pre>''')
    d.p(join_links(file_link(ROOT/"mark_model.py","紧凑模型入口"),file_link(ROOT/"retained.py","保留截面入口"),
                   file_link(HERE/"geometry_matrix.py","跨样品几何矩阵程序")))
    d.h2("参考文献","references")
    d.p("[1] Ansys Optics，"+external("https://optics.ansys.com/hc/en-us/articles/4414575008787-RCWA-Solver-Introduction",
        "RCWA Solver Introduction")+"。")
    d.p("[2] AH53 参数建模研究，"+file_link(ROOT/"report.html","首轮平坦化双膜的拟合、求解与扫描数据")+"。")
    d.p("[3] Ansys Optics，"+external("https://optics.ansys.com/hc/en-us/articles/12959229278611-RCWA-Solver-Simulation-Object",
        "RCWA Solver Simulation Object")+"。")
    css = '''
html {scroll-behavior:smooth}
body {margin:0;background:#f5f6f2;color:#182623;font:16.5px/1.78 "Microsoft YaHei","Noto Sans",sans-serif}
main {max-width:1090px;margin:auto;padding:60px 52px 105px;background:#fff}
header {padding:10px 0 30px;border-bottom:1px solid #cbd8d0}
h1,h2,h3 {line-height:1.27;letter-spacing:.013em;margin:0}
h1 {font-size:clamp(29px,4.9vw,49px);font-weight:660;max-width:24em}
.kicker,.subtitle {color:#396454}
.kicker {letter-spacing:.13em;font-size:13px;margin-bottom:15px}
.subtitle {margin-top:13px}
h2 {margin:52px 0 18px;font-size:26px;padding-bottom:9px;border-bottom:1px solid #d3ded8}
h3 {font-size:20px;margin:37px 0 14px}
p {margin:14px 0 17px;max-width:70em}
a {color:#135d50;text-decoration-thickness:.07em;text-underline-offset:.16em}
a:focus-visible {outline:2px solid #147464;outline-offset:3px}
nav {display:flex;flex-wrap:wrap;gap:16px 27px;border-block:1px solid #d3ded8;padding:10px 0;margin-top:26px}
.scroll {overflow:auto;margin:14px 0 6px}
table {width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
caption {font-weight:650;text-align:left;padding:8px 0 11px;color:#183c31}
th,td {text-align:left;vertical-align:top;padding:9px 12px;border-bottom:1px solid #e0e9e3;white-space:nowrap}
th {background:#eaf2ed;color:#28463a}
td .long {white-space:normal;display:block;min-width:230px}
.table-note,figcaption {color:#4e655a;font-size:13px;margin-top:6px}
.equation {display:flex;justify-content:space-between;align-items:center;color:#213a35;background:#eef4ef;
           padding:13px 18px;font:18px/1.5 "Cambria Math","Microsoft YaHei",sans-serif;margin:18px 0}
figure {margin:20px 0 24px}
img {display:block;width:100%;height:auto;border:1px solid #e0e9e3}
pre {padding:15px 20px;background:#edf3ee;overflow:auto;font:14px/1.62 Consolas,monospace}
@media(max-width:660px){main{padding:32px 20px 65px}h2{font-size:23px}th,td{padding:7px 9px}}
@media print {main{padding:0}body{background:white}h2,h3{break-after:avoid}figure,tr{break-inside:avoid}}
'''
    output = ROOT/"report_textbook.html"
    output.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                      '<meta name="viewport" content="width=device-width,initial-scale=1">'
                      '<title>Coventor 三维对准标记的参数化可迁移性</title>'
                      f"<style>{css}</style><main>" + "\n".join(d.parts) + "</main></html>\n",encoding="utf-8")
    print(output)


if __name__=="__main__":
    write()
