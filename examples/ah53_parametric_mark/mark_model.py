"""Fit, generate, sweep and validate a compact three-dimensional stripe mark."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from rcwa_backend import HERE, K_DEFAULT, PLANAR_VARIED, baseline_interfaces, export, preserve_native_silicon, read_json, solve, write_json

DEFAULT_NOMINAL = {
    "bar_centers_x_um":[20.8,24.,27.2], "line_width_nm":1600., "length_nm":20000.,
    "pitch_nm":3200., "bar_count":3, "center_y_um":0., "top_nm":500., "depth_nm":300.,
}
BUDGETS = (0, 64, 256, 512)


def fit(source, out, nominal=None):
    from wafer import NativeField
    from films import fit_films
    from retained import choose_planes
    from silicon import fit_silicon_v2

    source = Path(source).resolve()
    out = Path(out).resolve()
    start = time.perf_counter()
    field = NativeField(source)
    try:
        bounds = [field.origin[0], field.upper[0], field.origin[1], field.upper[1]]
        silicon, si_coeff, si_audit = fit_silicon_v2(field, DEFAULT_NOMINAL, overrides=nominal)
        films, film_coeff, film_audit = fit_films(field)
        identity = {"sha256":field.meta["source_sha256"], "name":source.name,
                    "pitch_nm":field.pitch*1000, "dimensions_xyz":field.shape.tolist(),
                    "origin_um":field.origin.tolist(), "materials":field.meta["source_materials"]}
        if identity["sha256"]==PLANAR_VARIED:
            rcwa={"interfaces_um":baseline_interfaces()}
        else:
            coarse,extent,feature=choose_planes(field,10.)
            fine,_,_=choose_planes(field,5.)
            rcwa={"interfaces_um":{"60":coarse.tolist(),"80":fine.tolist()}, "source_extent_um":list(extent),
                  "source_feature_um":list(feature), "silicon_origin_parameters":[silicon["top_nm"],silicon["depth_nm"]]}
    finally:
        field.h.close()
    if set(si_coeff) & set(film_coeff):
        raise ValueError("Coefficient names must be unique across the material models")
    out.mkdir(parents=True, exist_ok=True)
    table = {**si_coeff, **film_coeff}
    path = out/"coefficients.npz"
    np.savez_compressed(path, **table)
    model = {"schema":1, "maximum_budget":512, "source":identity, "bounds_um":list(map(float,bounds)),
             "coefficients":path.name, "coefficient_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
             "silicon":silicon, "films":films, "rcwa":rcwa}
    write_json(out/"model.json", model)
    write_json(out/"fit_audit.json", {"silicon":si_audit, "films":film_audit,
               "array_entries":{name:int(np.size(array)) for name,array in table.items()},
               "package_bytes":sum((out/name).stat().st_size for name in (path.name,"model.json")),
               "fit_s":time.perf_counter()-start})
    return out/"model.json"


def load_model(path):
    path = Path(path).resolve()
    model = read_json(path)
    if model["schema"] != 1:
        raise ValueError("Unsupported model schema")
    coeff = path.parent / model["coefficients"]
    if hashlib.sha256(coeff.read_bytes()).hexdigest() != model["coefficient_sha256"]:
        raise ValueError("The coefficients do not match the parameter file")
    with np.load(coeff, allow_pickle=False) as arrays:
        return model, dict(arrays)


def pack(model_path, out, budget):
    from silicon import counts

    m, data = load_model(model_path)
    if budget > m.get("maximum_budget",512):
        raise ValueError("The package has fewer retained coefficients")
    if "si_z_split" not in data:
        raise ValueError("Compact per-budget packaging expects the refined silicon fit")
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    _, long, ends = counts(budget)
    foot = round(long*.6)
    n_rows = {"foot":foot,"wall":long-foot,"end":ends}
    selected = {}
    for name, array in data.items():
        if name.startswith("si_floor_b") and not name.startswith(("si_floor_b0_",f"si_floor_b{budget}_")):
            continue
        for key, count in n_rows.items():
            if name in (f"si_{key}_index",f"si_{key}_value"):
                array=array[:count]
                break
        selected[name]=array
    coeff=out/"coefficients.npz"
    np.savez_compressed(coeff,**selected)
    m["coefficient_sha256"]=hashlib.sha256(coeff.read_bytes()).hexdigest()
    m["maximum_budget"]=budget
    write_json(out/"model.json",m)
    return (out/"model.json").stat().st_size+coeff.stat().st_size


def objects(model, coeff, budget):
    from films import Film
    from silicon import Silicon

    if budget>model.get("maximum_budget",512):
        raise ValueError("This parameter package does not contain the requested coefficient budget")
    floor_key=f"si_floor_b{budget}_values"
    if "si_z_split" in coeff and floor_key not in coeff:
        raise ValueError("This parameter package contains only the base and its packaged fit tier")
    silicon = Silicon(model["silicon"], coeff, budget)
    films = Film(model["films"], coeff)
    return silicon, films if films.present else None


def generate(model_path, out, budget, layers, *, flat=False, matched=False, changes=None):
    start = time.perf_counter()
    model, coeff = load_model(model_path)
    model = copy.deepcopy(model)
    for key, value in (changes or {}).items():
        keys = key.split(".")
        target = model
        for part in keys[:-1]:
            target = target[part]
        if keys[-1] not in target or target[keys[-1]] is None:
            raise ValueError(f"Unknown or inactive parameter {key}")
        target[keys[-1]] = value
    if matched:
        allowable = {"silicon.ler.scale","silicon.ler.mode","silicon.ler.seed","silicon.ler.rms_nm",
                     "silicon.ler.correlation_length_nm","films.nitride_thickness_nm"}
        if set(changes or {})-allowable:
            raise ValueError("Use a regenerated Z grid when changing the mean silicon or oxide geometry")
        if "films.nitride_thickness_nm" in (changes or {}):
            original, _ = load_model(model_path)
            model["rcwa"]["nitride_shift_nm"] = model["films"]["nitride_thickness_nm"]-original["films"]["nitride_thickness_nm"]
    out = Path(out).resolve()
    settings = {"budget":budget, "layers":layers, "flat":flat, "matched":matched, "changes":changes or {},
                "model_sha256":hashlib.sha256(Path(model_path).read_bytes()).hexdigest()}
    already = out/"generation.json"
    if already.is_file():
        if read_json(already)["settings"] != settings:
            raise FileExistsError(f"{out} already contains a different geometry")
        if (out/"manifest.json").is_file():
            return read_json(out/"manifest.json")
    s, f = objects(model, coeff, budget)
    result = export(model, s, f, out, flat=flat, layers=layers, matched=matched)
    write_json(already, {"settings":settings, "silicon":model["silicon"], "films":model["films"],
                         "generation_s":time.perf_counter()-start})
    return result


def parameter(text):
    name, raw = text.split("=",1)
    return name, json.loads(raw)


def sweep(model_path, out, name, values, budget, layers, k, run):
    paths = []
    for i,value in enumerate(values):
        pod = Path(out) / f"{i:02d}"
        manifest = generate(model_path, pod, budget, layers, changes={name:value})
        where = solve(manifest,k) if run else None
        write_json(pod/"sweep_value.json", {"parameter":name,"value":value,
                                            "report":str(where/"report.json") if where else None})
        if where is not None:
            paths.append((name,value,where))
    if paths:
        from optics import sweep_metrics
        sweep_metrics(paths,Path(out)/"optical_sweep.csv")


def validate(source, model_path, out, budget, detailed=True):
    from validation import validate_geometry

    model, coeff = load_model(model_path)
    s, f = objects(model, coeff, budget)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    source = Path(source)
    audit_path = Path(model_path).parent/"fit_audit.json"
    holdout = []
    if audit_path.is_file() and hashlib.sha256(source.read_bytes()).hexdigest() == model["source"]["sha256"]:
        holdout = read_json(audit_path)["silicon"]["holdout_y_um"]
    raw = validate_geometry(source, s, f, out, detailed=detailed, holdout_y_um=holdout)
    write_json(out/"geometry_metrics.json", raw)


def validate_optics(model_path, out, budget, native_pair, layers, k):
    from optics import compare_models

    fitted = []
    for tag in ("flat","varied"):
        m = generate(model_path,Path(out)/tag,budget,layers,flat=tag=="flat",matched=True)
        fitted.append(solve(m,k))
    return compare_models(*native_pair,*fitted,out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    fit_parser = commands.add_parser("fit", help="extract compact shape parameters directly from VDATA")
    fit_parser.add_argument("vdata",type=Path)
    fit_parser.add_argument("out",type=Path)
    fit_parser.add_argument("--nominal",type=Path,help="JSON overriding nominal stripe dimensions and layout")
    for command in ("generate","sweep","validate"):
        entry = commands.add_parser(command)
        entry.add_argument("model",type=Path)
        entry.add_argument("out",type=Path)
        entry.add_argument("--budget",type=int,choices=BUDGETS)
        if command in ("generate","sweep"):
            entry.add_argument("--layers",type=int,choices=(60,80),default=60)
            entry.add_argument("--k",type=int,default=K_DEFAULT)
            entry.add_argument("--solve",action="store_true")
        if command == "generate":
            entry.add_argument("--set",type=parameter,nargs="+",default=[])
            entry.add_argument("--flat",action="store_true")
            entry.add_argument("--matched",action="store_true",help="use original reference planes at baseline geometry")
            entry.add_argument("--native-silicon",type=Path,metavar="MANIFEST",
                               help="reuse original Lumerical Si layer package and generate only the tuned films")
        elif command == "sweep":
            entry.add_argument("parameter")
            entry.add_argument("values",nargs="+",type=json.loads)
        else:
            entry.add_argument("--vdata",type=Path)
            entry.add_argument("--native-rcwa",type=Path,nargs=2,metavar=("FLAT","VARIED"))
            entry.add_argument("--layers",type=int,choices=(60,80),default=60)
            entry.add_argument("--k",type=int,default=K_DEFAULT)
            entry.add_argument("--quick",action="store_true")
    args = parser.parse_args()
    if args.action == "fit":
        print(fit(args.vdata,args.out,read_json(args.nominal) if args.nominal else None))
        return
    if args.budget is None:
        args.budget=read_json(args.model).get("maximum_budget",256)
    if args.action == "generate":
        if args.native_silicon and any(key.startswith("silicon.") for key,_ in args.set):
            parser.error("--native-silicon uses a fixed silicon geometry. Edit a film parameter.")
        manifest_folder=args.out/"fitted" if args.native_silicon else args.out
        result = generate(args.model,manifest_folder,args.budget,args.layers,flat=args.flat,
                          matched=args.matched or bool(args.native_silicon),
                          changes=dict(args.set))
        if args.native_silicon:
            result=preserve_native_silicon(result,args.native_silicon,args.out)
        print(solve(result,args.k) if args.solve else args.out/"manifest.json")
    elif args.action == "sweep":
        sweep(args.model,args.out,args.parameter,args.values,args.budget,args.layers,args.k,args.solve)
    else:
        if not (args.vdata or args.native_rcwa):
            parser.error("validate expects --vdata and/or --native-rcwa")
        if args.vdata:
            validate(args.vdata,args.model,args.out,args.budget,not args.quick)
        if args.native_rcwa:
            validate_optics(args.model,args.out,args.budget,args.native_rcwa,args.layers,args.k)


if __name__ == "__main__":
    main()
