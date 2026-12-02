"""Build the Chinese readout from completed geometry and native optical comparisons."""

import csv
import html
from pathlib import Path

import numpy as np

from rcwa_backend import HERE, read_json


def link(path, label):
    return f'<a href="{html.escape(str(path).replace(chr(92),"/"), quote=True)}">{html.escape(label)}</a>'


def optics_plot(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False})
    with np.load(directory/"scan_curves.npz") as x:
        scan=x["x_nm"]/1000
        fig,axes=plt.subplots(2,2,figsize=(10.5,5.8),sharex=True,layout="constrained")
        for i,pol in enumerate(("s","p")):
            a,b,c,d=[100*x[f"{pol}_{k}"] for k in ("native_flat","native_varied","fit_flat","fit_varied")]
            for col, old, new, name in ((0,b,d,"起伏膜样品"),(1,b-a,d-c,"起伏膜减平膜")):
                ax=axes[i,col]
                ax.plot(scan,old,color="#195f74",label="原体素重建")
                ax.plot(scan,new,"--",color="#a65316",label="参数模型")
                ax.set(title=f"{pol} 偏振 · {name}",ylabel="相对入射功率（百分点）")
                ax.legend(frameon=False)
                ax.grid(alpha=.16)
                if i==1:
                    ax.set_xlabel("共同扫描原点的 X 位移（µm）")
    fig.savefig(directory/"rcwa_scan_comparison.png",dpi=155)
    plt.close(fig)


def number(value, digits=4):
    return "未定义" if value is None else f"{value:.{digits}f}"


def table(headers, rows):
    head="".join(f"<th>{t}</th>" for t in headers)
    body="".join("<tr>"+"".join(f"<td>{v}</td>" for v in row)+"</tr>" for row in rows)
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def run():
    root=HERE
    model_folder="refined_calibration" if (root/"refined_calibration/model.json").is_file() else "calibration"
    fit=read_json(root/model_folder/"fit_audit.json")
    rows=[]
    reports=sorted((root/"validation").glob("*/optics.json"))+[root/k/"optics.json" for k in ("film_only","film_section_area")]
    for path in (p for p in reports if p.is_file()):
        q=read_json(path)
        mark=lambda v:"通过" if v else "超出门槛"
        s=q["samples"]
        d=q["film_effect"]
        worst=lambda rows,key:max((r[key] for r in rows if r[key] is not None),default=None)
        title={"budget512_z60_k217":"早期硅模型，512 档","film_only":"原硅＋低阶拟合膜",
               "film_section_area":"原硅＋截面覆盖面积校正膜"}.get(path.parent.name,path.parent.name)
        rows.append((path,q,[title,number(worst(s,"axial_position_error_nm")),number(worst(s,"curve_error_pct"),3),
                     number(worst(d,"axial_position_error_nm")),number(worst(d,"curve_error_pct"),3),
                     mark(q["pass_sample"]),mark(q["pass_film_effect"])]))
    candidates = [p for p in rows if p[0].parent.name.startswith(("fit_budget","regularized_budget","combined_budget"))
                  and p[0].parent.name.endswith("z60_k217")]
    preferred = None
    if candidates:
        from experiment import COMBINED, REGULARIZED, best_model
        m,n=best_model()
        prefix="combined" if m==COMBINED else "regularized" if m==REGULARIZED else "fit"
        preferred=next(p for p in candidates if p[0].parent.name==f"{prefix}_budget{n}_z60_k217")
    index = '''<!doctype html><html lang="zh-Hans"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AH53 三维结构参数化与 RCWA 验证</title>
<style>body{margin:44px auto 60px;max-width:1060px;padding:0 22px;font:16px/1.68 "Microsoft YaHei",sans-serif;color:#1b3242}h1,h2,h3{line-height:1.3}a{color:#126474}table{border-collapse:collapse;white-space:nowrap;font-size:14px}td,th{padding:9px 11px;border-bottom:1px solid #cad7db;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#edf3f5}img{width:100%;height:auto}.scroll{overflow-x:auto}code{background:#edf3f5;padding:2px 4px}</style>
<h1>AH53 三维结构参数化与 RCWA 验证</h1>
<p>从带双膜的 Coventor 晶圆拟合有限长硅条、浅沟底和两个膜面。参数文件保存可以直接编辑的距离、角度和粗糙度。紧凑系数保留形貌随位置变化的细节。用同一份参数调回初值可以复现拟合模型，用同一种子可以重复生成统计粗糙度。</p>'''
    parts=[index]
    if (root/"report_textbook.html").is_file():
        parts.append('<p>独立晶圆、强粗糙样品和共形膜的跨样品实算已整理在 '+link("report_textbook.html","新版教材式报告")+'。</p>')
    if preferred:
        parts.append('<p><strong>现在可以改参数直接生成和扫描。</strong>同一零点对比下，整件紧凑模型的膜效应能较好复现，绝对对准位置仍超出 0.1 nm。已校核的膜面保真路径使用原硅分层几何和参数化薄膜。下表分别给出单件及膜差分的偏差。</p>')
    parts.append(f'<p>参数与全部系数合计 {fit["package_bytes"]/1000:.2f} kB。{link(model_folder+"/model.json","打开参数文件")} · {link(model_folder+"/coefficients.npz","系数文件")} · {link(model_folder+"/fit_audit.json","拟合和留出数据")} · {link("README.md","本机使用说明")}</p>')
    parts.append('<h2>原体素与参数几何的偏差</h2>')
    size_model=root/"model_packages/size_comparison.json"
    if size_model.is_file():
        sizes=read_json(size_model)
        parts.append('<p>各档可单独保存，包中含可编辑参数、基础的硅和膜面拟合系数，以及相应档位的补充系数。以下体积只计可以重建几何的两个文件。</p>')
        parts.append(table(["系数上限","实保留附加系数","参数包 kB"],[(q["requested"],q["retained"],f'{q["bytes"]/1000:.2f}') for q in sizes]))
    geom=sorted((root/"geometry").glob("*/geometry_metrics.json"))
    geom_summary=root/"geometry/geometry_summary.csv"
    if geom_summary.is_file():
        with geom_summary.open(encoding="utf-8-sig",newline="") as fp:
            info=list(csv.DictReader(fp))
        parts.append(table(["样品或模型","Z 积分取样数","硅体积绝对偏差 µm³","沟底等效高度 P95 nm","Z=490 nm 轮廓 P95 nm"],
            [(q["case"],q["z_quadrature"],f'{float(q["silicon_abs_fraction_error_um3"]):.4f}',
              f'{float(q["trench_height_p95_abs_nm"]):.2f}',f'{float(q["near_top_slice_contour_p95_nm"]):.2f}') for q in info]))
        parts.append('<p>浅沟底接近水平，单点和三点 Z 积分的结果会明显不同。比较不同系数档时可先看同一高度的轮廓。体积分量优先读取三点结果。末刻比 0.25 的独立晶圆用相同的参数模型族重新拟合，近顶长边位置 RMS 为 0.86–1.37 nm。沿用 0.75 晶圆的原参数则为 19.50–20.50 nm。这里验证了模型族处理另一种形貌的能力。</p>')
    for data in geom:
        figure=data.with_name("geometry_comparison.png")
        detail=data.with_name("geometry_detail.png")
        extra=" · "+link(detail.relative_to(root),"局部轮廓放大") if detail.is_file() else ""
        parts.append(f'<p>{html.escape(data.parent.name)}<br>{link(data.relative_to(root),"体素占比、截面和边缘量测")}{extra}</p>')
        if figure.is_file() and data.parent.name in ("budget512","cap_regularized512"):
            parts.append(f'<img src="{figure.relative_to(root).as_posix()}" alt="参数与原件截面及边缘误差">')
    parts.append('''<h2>同条件的原生 RCWA 比较</h2>
<p>每一档分别计算平膜和起伏膜。用相同相位参考面对比单件，同时对比两种几何给出的“起伏减平坦”结果。曲线用共同扫描坐标逐点比较。单件用原体素曲线的峰值归一化，膜效应用原体素差分曲线的峰值归一化。位置容差为 0.1 nm，曲线容差为 1%。</p>''')
    if rows:
        parts.append(table(["附加形貌系数 · 分层 · K","单件位置偏差 nm","单件曲线偏差 %","膜差分位移偏差 nm","膜差分曲线偏差 %","单件","膜效应"],
                           (r for _,_,r in rows)))
        parts.append("<p>"+" · ".join(link(p.relative_to(root),p.parent.name+" 原始结果") for p,_,_ in rows)+"</p>")
    if preferred:
        path=preferred[0]
        optics_plot(path.parent)
        parts.append(f'<img src="{path.with_name("rcwa_scan_comparison.png").relative_to(root).as_posix()}" alt="单件与膜效应的原生扫描曲线对比">')
        fsp=path.parent/"varied/runs/s60_k217_x256_y448/parametric/AH53_RCWA.fsp"
        if fsp.is_file():
            parts.append("<p>"+link(fsp.relative_to(root),"打开这个参数几何的 Lumerical 工程")+"</p>")
    hybrid=root/"film_section_area/optics.json"
    if hybrid.is_file():
        stats=read_json(hybrid)
        err=max(r["curve_error_pct"] for r in stats["film_effect"])
        shift=max(r["axial_position_error_nm"] for r in stats["film_effect"])
        parts.append(f'<p>只改变薄膜时，保留原硅的分层包可以消除地下硅近似误差。低阶膜使用截面覆盖面积校正后的配对误差为 {err:.3f}% 和 {shift:.6f} nm。{link("area_calibration/model.json","截面面积校正参数")} · {link("film_section_area/runs/s60_k217_x256_y448/parametric_film_only/AH53_RCWA.fsp","原硅与参数膜工程")}</p>')
    parts.append('<h2>改参数后重新生成的结构</h2>')
    if (root/"sweeps/sweep_geometry.png").exists():
        measurements=read_json(root/"sweeps/measured_sweep_geometry.json")
        with (root/"sweeps/optical_sweep.csv").open(encoding="utf-8-sig",newline="") as fp:
            optical=list(csv.DictReader(fp))
        sweep_rows=[]
        for i,(geom,s,p) in enumerate(zip(measurements,optical[::2],optical[1::2])):
            label="原拟合值" if i==0 else (
                f'短尺度起伏系数 {float(s["value"]):g}' if s["parameter"]=="ler_scale"
                else f'氮化硅厚度偏移 {float(s["value"]):+g} nm')
            mean_ler=np.mean([q["rms_nm"] for q in geom["edge_ler"]])
            sweep_rows.append([label,f'{geom["mean_nitride_thickness_nm"]:.3f}',f'{mean_ler:.3f}',
                               *(f'{float(q["baseline_difference_position_nm"]):+.4f}' for q in (s,p))])
        parts += ['<p>LER 扫描在同一条边上缩放短尺度起伏，氮化硅厚度扫描上下各调 5 nm。下图给出每个点生成的截面和近顶边缘。</p>',
                  table(["扫描点","氮化硅实生成平均厚度 nm","近顶六边平均 LER nm","s 等效位置变化 nm","p 等效位置变化 nm"],sweep_rows),
                  '<p>表内 LER 含长边的缓慢形变。旋钮只缩放短尺度残差，所以整体 RMS 不会按相同比例变化。位置用该参数模型自己的基准做差，原生工艺复现的准确度仍以原件和拟合件的固定条件对照为准。</p>',
                  '<img src="sweeps/sweep_geometry.png" alt="五个扫描点的截面与长边形貌">',
                  '<p>'+link("sweeps/measured_sweep_geometry.json","生成后实际量测")+' · '+link("sweeps/optical_sweep.csv","原生扫参曲线读数")+' · '+link("scan_model/model.json","用于这组扫描的参数")+'</p>']
    (root/"report.html").write_text("\n".join(parts)+"\n</html>\n",encoding="utf-8")


if __name__=="__main__":
    run()
