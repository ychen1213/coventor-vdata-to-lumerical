"""Compare frozen and current compact geometry converters on fixed Coventor exports."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
MODEL_ROOT = HERE.parent
PROJECTS = MODEL_ROOT.parent
BASELINE = HERE / "before"
NOMINAL = {
    "bar_centers_x_um": [20.8, 24.0, 27.2], "line_width_nm": 1600., "length_nm": 20000.,
    "pitch_nm": 3200., "bar_count": 3, "center_y_um": 0., "top_nm": 500., "depth_nm": 300.,
}
CASE_INPUTS = {
    "ideal20": ("AH53_Process_Tutorial/validation/ideal_20nm_20261025/AH53_Ideal.vdata",
                "Coventor ideal, 20 nm, three stripes"),
    "smooth20": ("AH53_LowLER_Process/cases/pr00_grid20/AH53.vdata",
                 "Coventor, PR noise disabled, 20 nm"),
    "low25_10": ("AH53_LowLER_Process/cases/pr05_grid10_finish025/AH53.vdata",
                 "Coventor, PR RMS input 0.5 nm, finish lateral ratio 0.25, 10 nm"),
    "low75_10": ("AH53_LowLER_Process/cases/pr05_grid10_finish075/AH53.vdata",
                 "Coventor, PR RMS input 0.5 nm, finish lateral ratio 0.75, 10 nm"),
    "low75_20": ("AH53_LowLER_Process/cases/pr05_grid20_finish075/AH53.vdata",
                 "Coventor, PR RMS input 0.5 nm, finish lateral ratio 0.75, 20 nm"),
    "rough20": ("AH53_Si_300nm_Nonideal/AH53_Si_300nm_Nonideal.vdata",
                "Coventor nonideal taper/loading/trim, PR RMS input 60 nm, 20 nm"),
    "wide20": ("AH53_Si_300nm_Raised/AH53_Si_300nm_Raised.vdata",
               "Coventor ideal, 72 × 28 um, four groups of three stripes, 20 nm"),
    "planar_anchor": ("AH53_RCWA_Multifilm_Convergence/process/planar_varied/AH53_films.vdata",
                      "Previously delivered training wafer, planarized SiO2 + nonuniform Si3N4, 10 nm"),
    "planar_flat": ("AH53_RCWA_Multifilm_Convergence/process/planar_control/AH53_films.vdata",
                    "Coventor ideal top film, same etched silicon as planar anchor, 10 nm"),
    "conformal": ("AH53_RCWA_Multifilm_Convergence/process/varied/AH53_films.vdata",
                  "Coventor conformal unequal double-film variant, 10 nm"),
    "local_recess": ("AH53_RCWA_Multifilm_Study/process_films/native40_local15_30/AH53_films.vdata",
                     "Coventor local SiO2 selective etch, 4 × 0.24 um mask, 15 nm nominal, 10 nm grid"),
    "irregular": ("VDATA_Standalone_Validation/irregular_accuracy_20261027/synthetic_irregular/synthetic_irregular.vdata",
                  "Synthetic VDATA regression of irregular shape, kept separate from Coventor wafers"),
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def modules(stage):
    # The frozen snapshot lives two directories below the original location.
    # Use the original backend for its absolute dependency discovery only.
    sys.path.insert(0, str(MODEL_ROOT))
    import rcwa_backend
    if stage == "before":
        sys.path.insert(0, str(BASELINE))
    import mark_model
    import validation
    from vdata_standalone.reader import inspect_vdata
    assert Path(mark_model.__file__).parent == (BASELINE if stage == "before" else MODEL_ROOT)
    assert Path(validation.__file__).parent == (BASELINE if stage == "before" else MODEL_ROOT)
    original_intervals = validation.intervals
    def fit_intervals(model):
        original = original_intervals(model)
        return (getattr(model,"centers",original[0]),*original[1:])
    validation.intervals=fit_intervals
    return mark_model, validation, inspect_vdata


def nominal_for(case):
    p = dict(NOMINAL)
    if case == "wide20":
        rows = load_json(PROJECTS / "AH53_Si_300nm_Raised/parameters.json")["protected_ridge_boxes"]
        centers = [(x0+x1)*.5 for x0,_,x1,_ in rows]
        p.update(bar_count=len(centers), bar_centers_x_um=centers)
    return p


def summary(result, geometry):
    material = geometry["material_comparison"]["wafer"]["materials"]
    si = material["Si"]
    result["silicon_wrong_volume_um3"] = si["integrated_absolute_error_um3"]
    result["silicon_wrong_volume_percent"] = (
        si["integrated_absolute_error_um3"]/si["native_volume_um3"]*100)
    result["native_si_um3"] = si["native_volume_um3"]
    result["trench_height_p95_nm"] = geometry["trench_equivalent_si_height_nm"]["p95_abs"]
    result["native_rising_crossings"] = geometry["rising_silicon_crossings"]["native"]
    result["parametric_rising_crossings"] = geometry["rising_silicon_crossings"]["parametric"]
    table = geometry["edge_CD_LER"]
    top = max(r["z_nm"] for r in table)
    high = [r for r in table if r["z_nm"]==top and r["side"] in ("L","R")]
    finite = lambda rows: [v for v in rows if v is not None]
    native_ler = finite(r["native_LER_rms_nm"] for r in high)
    fitted_ler = finite(r["parametric_LER_rms_nm"] for r in high)
    edge_errors = finite(r["edge_error_nm"]["rms"] for r in high)
    result.update(native_top_ler_min_nm=min(native_ler,default=None), native_top_ler_max_nm=max(native_ler,default=None),
                  fitted_top_ler_min_nm=min(fitted_ler,default=None), fitted_top_ler_max_nm=max(fitted_ler,default=None),
                  top_edge_error_rms_max_nm=max(edge_errors,default=None), edge_z_nm=top)
    for label,pieces in (("shallow",geometry["contour_distance"][0]),("top",geometry["contour_distance"][-1])):
        result[label+"_contour_p95_nm"]=max(
            finite(pieces[k]["distance_nm"]["p95_abs"] for k in ("native_to_parametric","parametric_to_native")),
            default=None)
    for name,vals in geometry.get("film_height_error_nm",{}).items():
        result[name+"_error_rms_nm"]=vals["rms"]


def matched_sections(stage,case):
    """Recheck the same physical sections and edge windows for both programs."""
    out=HERE/"geometry_matrix"/stage/case
    entry=out/"case.json"
    if not entry.is_file():
        return
    result=load_json(entry)
    if result["status"]!="completed":
        return
    import numpy as np
    model, validation, _ = modules(stage)
    a,c=model.load_model(Path(result.get("evaluated_package_file",result["package_file"])))
    if stage=="before" and case!="planar_anchor":
        a["silicon"]["cap_regularization"]=True
    silicon,_=model.objects(a,c,512)
    nominal=nominal_for(case)

    class CommonCoordinates:
        def __init__(self, shape):
            self.params={**shape.params,**nominal}
            self.centers=np.asarray(nominal["bar_centers_x_um"])
            self.params["center_x_um"]=float(self.centers.mean())
            self.section=shape.section

    source=validation.NativeField(Path(result["source"]))
    try:
        x,y=[origin+(np.arange(n)+.5)*source.pitch for origin,n in zip(source.origin[:2],source.shape[:2])]
        data,*_=validation.compare_sections(source,CommonCoordinates(silicon),x,y,
                       float(source.pitch),False,out,())
    finally:
        source.h.close()
    data["coordinate_rule"]="Nominal measured-source window, x centers and z planes are fixed across model variants."
    save(out/"matched_sections.json",data)
    high=[q for q in data["edge_CD_LER"] if q["side"] in ("L","R") and q["z_nm"]==data["contour_distance"][-1]["z_nm"]]
    for field,func in (("native_LER_rms_nm",max),("parametric_LER_rms_nm",max)):
        result["fixed_"+field]=func((q[field] for q in high if q[field] is not None),default=None)
    result["fixed_top_edge_error_rms_max_nm"]=max(
        (q["edge_error_nm"]["rms"] for q in high if q["edge_error_nm"]["rms"] is not None),default=None)
    for label,row in (("top",data["contour_distance"][-1]),("shallow",data["contour_distance"][0])):
        vals=[row[d]["distance_nm"]["p95_abs"] for d in ("native_to_parametric","parametric_to_native")]
        result["fixed_"+label+"_contour_p95_nm"]=max((v for v in vals if v is not None),default=None)
    result["fixed_edge_z_nm"]=data["contour_distance"][-1]["z_nm"]
    result["fixed_sections_report"]=str(out/"matched_sections.json")
    save(entry,result)


def legacy_default_wide():
    """Probe the old CLI defaults without supplying the wide wafer's layout."""
    import numpy as np
    import shapely
    from shapely.geometry import box

    model, validation, _=modules("before")
    root=HERE/"wide_default_probe"
    source=(PROJECTS/CASE_INPUTS["wide20"][0]).resolve()
    raw=validation.NativeField(source)
    z=.490
    try:
        pitch=raw.pitch
        x,y=[np.r_[lo,lo+(np.arange(n)+.5)*pitch,hi]
             for lo,hi,n in zip(raw.origin[:2],raw.upper[:2],raw.shape[:2])]
        shape=validation.mask(raw.sample(z)[...,0],64,x,y,box(x[0],y[0],x[-1],y[-1]))
    finally:
        raw.h.close()
    result=dict(source=str(source),native_top_components=len(list(shapely.get_parts(shape))),sample_z_nm=490)
    try:
        path=root/"model/model.json"
        if not path.is_file():
            path=model.fit(source,root/"model")
        params,coeff=model.load_model(path)
        params["silicon"]["cap_regularization"]=True
        fitted,_=model.objects(params,coeff,512)
        section=fitted.section(z)
        result.update(status="completed",inferred_components=len(list(shapely.get_parts(section))),
                      symmetric_diff_um2=float(section.symmetric_difference(shape).area))
    except (ValueError,KeyError,AssertionError) as error:
        result.update(status="failed",error=str(error))
    save(root/"legacy_default.json",result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


def one(stage, case, detailed, *, fit_only=False, revision=None):
    model, validate, inspect = modules(stage)
    rel, description=CASE_INPUTS[case]
    source=(PROJECTS / rel).resolve()
    out=HERE/"geometry_matrix"/stage/case
    out.mkdir(parents=True,exist_ok=True)
    entry=out/"case.json"
    result={"case":case, "stage":stage, "source":str(source), "description":description,
            "vdata_bytes":source.stat().st_size, "provenance":"synthetic control" if case=="irregular" else "Coventor export",
            "mode": "fit-only" if fit_only else "detailed" if detailed else "quick",
            "status":"running"}
    directory=BASELINE if stage=="before" else MODEL_ROOT
    result["implementation_sha256"]={name:hashlib.sha256((directory/name).read_bytes()).hexdigest()
                                     for name in ("mark_model.py","silicon.py","films.py","validation.py")}
    started=time.perf_counter()
    step="inspect"
    if revision and entry.is_file():
        previous=out/f"before_{revision}.json"
        if not previous.is_file():
            save(previous,load_json(entry))
    try:
        meta=inspect(source)
        result.update(source_sha256=meta["source_sha256"], voxel_nm=meta["voxel_size_m"]*1e9,
                      dimensions_xyz=meta["dimensions_xyz"], origin_um=[v*1e6 for v in meta["origin_m"]],
                      material_names=[m["name"] for m in meta["materials"]])
        step="fit"
        package=out/(f"model_{revision}" if revision else "model")/"model.json"
        if stage=="before" and case=="planar_anchor":
            # The original shipped package includes both endpoint and film-area
            # calibration specific to its training wafer.
            package=MODEL_ROOT/"scan_model/model.json"
        elif not package.is_file():
            model.fit(source,package.parent,nominal_for(case) if stage=="before" else None)
        a,c=model.load_model(package)
        result["package_file"]=str(package)
        fit_json=package.parent/"fit_audit.json"
        audit=load_json(fit_json) if fit_json.exists() else {}
        holdout=audit.get("silicon",{}).get("holdout_y_um",[])
        if stage=="before" and case!="planar_anchor":
            # This correction already shipped with the old 512 model. Apply
            # its fixed formula from the old evaluator without changing fit.
            a["silicon"]["cap_regularization"]=True
            save(package.parent/"evaluated_model.json",a)
            result["evaluated_package_file"]=str(package.parent/"evaluated_model.json")
        result.update(package_bytes=package.stat().st_size+(package.parent/a["coefficients"]).stat().st_size,
                      fit_wall_s=audit.get("fit_s"),
                      fit_silicon_path=a["silicon"].get("representation"),
                      fit_film_path=a["films"].get("representation"),
                      bar_count=a["silicon"]["bar_count"])
        step="evaluate"
        s,f=model.objects(a,c,512)
        if not fit_only:
            step="geometry"
            g=validate.validate_geometry(source,s,f,out,detailed=detailed,holdout_y_um=holdout)
            result["geometry_file"]=str(out/"geometry_validation.json")
            summary(result,g)
        result["status"]="completed"
    except Exception as exc:
        result.update(status="failed", failed_step=step, error_type=type(exc).__name__, error=str(exc))
        (out/"traceback.txt").write_text(traceback.format_exc(),encoding="utf8")
    result["elapsed_s"]=time.perf_counter()-started
    save(entry,result)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)


def collect():
    rows=[]
    for stage in ("before","after"):
        for case in CASE_INPUTS:
            p=HERE/"geometry_matrix"/stage/case/"case.json"
            if p.is_file():
                row=load_json(p)
                package=row.get("package_file")
                if package:
                    audit_path=Path(package).parent/"fit_audit.json"
                    if audit_path.exists():
                        info=load_json(audit_path)
                        selection=info.get("silicon",{}).get("fit_selection",{})
                        row["compact_candidate_selected"]=selection.get("selected")
                        row["compact_candidate_scores"]=selection.get("candidates")
                rows.append(row)
    save(HERE/"geometry_matrix.json",rows)
    cols=list(dict.fromkeys(k for row in rows for k in row))
    path=HERE/"geometry_matrix.csv"
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w",newline="",encoding="utf-8-sig") as fo:
        writer=csv.DictWriter(fo,fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter
    import numpy as np

    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False})
    samples=load_json(HERE/"geometry_matrix.json")
    order=(("ideal20","理想"),("smooth20","平滑"),("low25_10","低 LER · 比 0.25 · 10 nm"),
           ("low75_10","低 LER · 比 0.75 · 10 nm"),("low75_20","低 LER · 比 0.75 · 20 nm"),
           ("rough20","高 LER"),("wide20","十二条宽域"),("planar_anchor","原起伏双膜"),
           ("planar_flat","平坦双膜"),("conformal","共形双膜"),("local_recess","局部凹槽"))
    rows={(r["stage"],r["case"]):r for r in samples}
    usable=[(tag,name) for tag,name in order if any(rows.get((stage,tag),{}).get("status")=="completed" for stage in ("before","after"))]
    positions=np.arange(len(usable))
    fig, axis=plt.subplots(1,2,figsize=(12,5.5),sharey=True,layout="constrained")
    for ax,key,title in zip(axis,("top_edge_error_rms_max_nm","shallow_contour_p95_nm"),
                             ("(a) 490 nm 截面长边位置误差","(b) 240 nm 水平轮廓误差")):
        all_values=[]
        for stage,shift,label,color in (("before",-.16,"旧程序","#395f84"),("after",.16,"更新程序","#ba6936")):
            case_rows=[rows.get((stage,tag),{}) for tag,_ in usable]
            values=[row.get("fixed_"+key,row.get(key)) for row in case_rows]
            keep=[i for i,v in enumerate(values) if v is not None]
            all_values.extend(values[i] for i in keep)
            ax.scatter([values[i] for i in keep],positions[keep]+shift,s=35,label=label,color=color)
        ax.set_yticks(positions,[name for _,name in usable])
        ax.set_xscale("symlog",linthresh=.1)
        left,right=-.006,max(1.,max(all_values,default=0.)*1.35)
        ax.set_xlim(left,right)
        ax.set_xticks([v for v in (0,.1,1,10,100,300) if v<=right])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:g}"))
        xlabel="各测量边的最大 RMS（nm）" if key.startswith("top") else "双向轮廓距离 P95 的较大值（nm）"
        ax.set(xlabel=xlabel,title=title)
        ax.grid(alpha=.22)
        ax.legend(frameon=False)
    axis[0].invert_yaxis()
    fig.savefig(HERE/"geometry_matrix.png",dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("before","after","summarize","wide-default"))
    p.add_argument("--cases",nargs="+",choices=tuple(CASE_INPUTS),default=list(CASE_INPUTS))
    p.add_argument("--detailed",action="store_true")
    p.add_argument("--fit-only",action="store_true")
    p.add_argument("--force",action="store_true")
    p.add_argument("--revision",choices=("v2","v3","v4"),help="Refit to a distinct package and retain the previous case row")
    p.add_argument("--fixed-sections",action="store_true",help="Check matching physical Z sections for completed rows only")
    p.add_argument("--child",action="store_true",help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.stage=="summarize":
        collect()
        figure()
    elif args.stage=="wide-default":
        legacy_default_wide()
    elif args.child and args.fixed_sections:
        matched_sections(args.stage,args.cases[0])
    elif args.child:
        one(args.stage,args.cases[0],args.detailed,fit_only=args.fit_only,revision=args.revision)
    else:
        for case in args.cases:
            path=HERE/"geometry_matrix"/args.stage/case/"case.json"
            if path.is_file() and not (args.force or args.revision or args.fixed_sections):
                continue
            cmd=[sys.executable,str(Path(__file__).resolve()),args.stage,"--child","--cases",case]
            cmd.extend(["--detailed"] if args.detailed else [])
            cmd.extend(["--fit-only"] if args.fit_only else [])
            cmd.extend(["--revision",args.revision] if args.revision else [])
            cmd.extend(["--fixed-sections"] if args.fixed_sections else [])
            subprocess.run(cmd, check=True)
            collect()


if __name__=="__main__":
    main()
