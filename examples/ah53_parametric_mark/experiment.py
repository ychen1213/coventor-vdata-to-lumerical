"""Run the AH53 calibration pairs and make one-variable geometry sweeps."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from mark_model import BUDGETS, fit, generate, load_model, pack
from optics import compare_models, sweep_metrics
from rcwa_backend import HERE, PREVIOUS, K_DEFAULT, K_HIGH, read_json, reference, solve, write_json

PROJECTS = HERE.parent
NATIVE = PROJECTS / "AH53_RCWA_Multifilm_Convergence/process/planar_varied/AH53_films.vdata"
INDEPENDENT = PROJECTS / "AH53_LowLER_Process/cases/pr05_grid10_finish025/AH53.vdata"
MODEL = HERE / "refined_calibration/model.json"
REGULARIZED = HERE / "cap_regularized_calibration/model.json"
COMBINED = HERE / "combined_calibration/model.json"
RESULTS = HERE / "validation"


def fit_cases(independent=False):
    for source, target in [(INDEPENDENT, HERE/"independent")] if independent else [(NATIVE, MODEL.parent)]:
        if not (target/"model.json").is_file():
            fit(source,target)


def test_budget(model_path, budget, layers, k):
    prefix = ("fit_budget" if model_path.resolve()==MODEL.resolve() else
              "combined_budget" if model_path.resolve()==COMBINED.resolve() else
              "regularized_budget" if model_path.resolve()==REGULARIZED.resolve() else "pilot_budget")
    root = RESULTS/f"{prefix}{budget}_z{layers}_k{k}"
    pair = {}
    for tag in ("flat","varied"):
        if prefix=="combined_budget" and tag=="flat" and budget==512 and layers==60 and k==217:
            prior=RESULTS/"regularized_budget512_z60_k217/flat/runs/s60_k217_x256_y448/parametric"
            if (prior/"optical_results.mat").is_file():
                pair[tag]=prior
                continue
        case = root/tag
        m = generate(model_path,case,budget,layers,flat=tag=="flat",matched=True)
        pair[tag] = solve(m,k)
    refs = {tag:reference(tag,layers,k) for tag in pair}
    measurements = compare_models(refs["flat"],refs["varied"],pair["flat"],pair["varied"],root)
    print(f"Budget {budget}, layers {layers}, K={measurements['k_actual']}: "
          f"sample pass={measurements['pass_sample']}, film-effect pass={measurements['pass_film_effect']}",flush=True)
    return measurements


def best_model(layers=60,k=K_DEFAULT):
    values = []
    variants = [(b,MODEL,"fit_budget") for b in BUDGETS]+[(512,REGULARIZED,"regularized_budget"),(512,COMBINED,"combined_budget")]
    for budget,m,prefix in variants:
        path = RESULTS/f"{prefix}{budget}_z{layers}_k{k}"/"optics.json"
        if path.is_file():
            r = read_json(path)
            score = max(max(q["axial_position_error_nm"]/.10,q["curve_error_pct"]/1.)
                        if q["axial_position_error_nm"] is not None and q["curve_error_pct"] is not None
                        else float("inf") for q in r["samples"]+r["film_effect"])
            values.append((score,budget,m,r))
    if not values:
        raise ValueError("There are no measured budgets")
    passed = [row for row in values if row[3]["pass_sample"] and row[3]["pass_film_effect"]]
    _,b,m,_ = min(passed,key=lambda row:(row[1],row[0])) if passed else min(values,key=lambda row:row[:2])
    return m,b


def vdata_free_package(model_path,budget):
    out = HERE/"scan_model"
    out.mkdir(exist_ok=True)
    pack(model_path,out,budget)
    return out/"model.json"


def calibrate_film_sections():
    from films import Film
    from rcwa_backend import film_coordinates

    m,d = load_model(MODEL)
    fit = Film(m["films"],d)
    x,y = film_coordinates(m["bounds_um"])
    heights=fit.heights(x[None,:],y[:,None])
    origin=(m["films"]["oxide_top_nm"], m["films"]["oxide_top_nm"]+m["films"]["nitride_thickness_nm"])
    original=read_json(PREVIOUS/"z/planar/film/s8/varied/reconstruction.json")
    area=(x[-1]-x[0])*(y[-1]-y[0])
    for i, (key,h,mean) in enumerate(zip(("film_oxide_section_curve","film_top_section_curve"),heights,origin),start=1):
        slices=[r for r in original["slices"] if r["material_index"]==i and 0.<r["area_um2"]<area]
        quantile=[1-r["area_um2"]/area for r in slices]
        d[key]=np.column_stack([np.quantile(h,quantile)*1000-mean,[r["mid_um"]*1000-mean for r in slices]])
    m["films"]["section_area_calibration"]=True
    out=HERE/"area_calibration"
    out.mkdir(exist_ok=True)
    path=out/"coefficients.npz"
    np.savez_compressed(path,**d)
    m["coefficient_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(out/"model.json",m)
    return out/"model.json"


def benchmark_films(area_calibrated=False):
    """Isolate the effect of fitting only the films, holding the Si reconstruction identical."""
    out = HERE/("film_section_area" if area_calibrated else "film_only")
    model = calibrate_film_sections() if area_calibrated else MODEL
    candidate = generate(model,out/"fitted",0,60,matched=True)
    original = PREVIOUS/"adaptive/geometry/adaptive_60"
    script = out/"import_stack.lsf"
    script.write_text("\n".join(
        f'feval("{p.as_posix()}");' for p in (
            original/"silicon/import_slices.lsf",out/"fitted/films/import_slices.lsf")),encoding="utf-8")
    manifest = read_json(original/"manifest.json")
    candidate["models"]={"parametric_film_only":str(script)}
    candidate["interfaces_um"]=manifest["interfaces_um"]
    candidate["results"]=str(out/"runs")
    candidate["source"]["original_silicon"]=manifest["source"]["bare_si_sha"]
    run = solve(candidate)
    flat, varied = (reference(tag,60,K_DEFAULT) for tag in ("flat","varied"))
    compare_models(flat,varied,flat,run,out)


def combine_best_geometry_parts():
    model = read_json(HERE/"area_calibration/model.json")
    model["silicon"] = read_json(REGULARIZED)["silicon"]
    COMBINED.parent.mkdir(exist_ok=True)
    payload=(HERE/"area_calibration/coefficients.npz").read_bytes()
    (COMBINED.parent/"coefficients.npz").write_bytes(payload)
    write_json(COMBINED,model)
    test_budget(COMBINED,512,60,K_DEFAULT)


def synthetic_sweeps(model_path,budget):
    prefix=("regularized_budget" if model_path.resolve()==REGULARIZED.resolve() else
            "combined_budget" if model_path.resolve()==COMBINED.resolve() else "fit_budget")
    baseline=RESULTS/f"{prefix}{budget}_z60_k217/varied"
    baseline_run=baseline/"runs/s60_k217_x256_y448/parametric"
    model_path = vdata_free_package(model_path,budget)
    model, _ = load_model(model_path)
    thickness = model["films"]["nitride_thickness_nm"]
    rows, folders = [("baseline",0.,baseline_run)], [baseline]
    settings = [("ler_scale",0.,{"silicon.ler.scale":0.}),
                ("ler_scale",.5,{"silicon.ler.scale":.5}),("nitride_offset_nm",-5.,{"films.nitride_thickness_nm":thickness-5}),
                ("nitride_offset_nm",5.,{"films.nitride_thickness_nm":thickness+5})]
    for label, value, edit in settings:
        base = HERE/"sweeps"/f"{label}_{value:g}"
        m = generate(model_path,base,budget,60,matched=True,changes=edit)
        folders.append(base)
        rows.append((label,value,solve(m,K_DEFAULT)))
    sweep_metrics(rows,HERE/"sweeps"/"optical_sweep.csv")
    from sweep_preview import preview
    preview(model_path,budget,folders,HERE/"sweeps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    first = sub.add_parser("fit")
    first.add_argument("--independent",action="store_true")
    trial = sub.add_parser("compare")
    trial.add_argument("--budget",type=int,choices=BUDGETS)
    trial.add_argument("--layers",type=int,default=60,choices=(60,80))
    trial.add_argument("--k",type=int,default=K_DEFAULT,choices=(K_DEFAULT,K_HIGH))
    trial.add_argument("--model",type=Path,default=MODEL)
    sub.add_parser("sweep")
    film = sub.add_parser("film-only")
    film.add_argument("--section-area",action="store_true")
    sub.add_parser("combined")
    a = parser.parse_args()
    if a.mode == "fit":
        fit_cases(a.independent)
    elif a.mode == "sweep":
        synthetic_sweeps(*best_model())
    elif a.mode == "film-only":
        benchmark_films(a.section_area)
    elif a.mode == "combined":
        combine_best_geometry_parts()
    else:
        if a.budget is None and a.layers==60 and a.k==K_DEFAULT:
            for budget in BUDGETS:
                test_budget(a.model,budget,a.layers,a.k)
        elif a.budget is None:
            model,budget=best_model()
            test_budget(model,budget,a.layers,a.k)
        else:
            test_budget(a.model,a.budget,a.layers,a.k)


if __name__ == "__main__":
    main()
