"""Compare each compact fit with its own source at identical solver settings."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from mark_model import generate as generate_compact
from rcwa_backend import read_json,solve,write_json
from pupil import coefficients,describe_pair,load,signal
from retained import archive as archive_retained, generate as generate_retained

K=217
CASE_TAGS={"strong20":"rough20","finish025_10":"low25_10","ideal20":"ideal20","conformal10":"conformal"}


def native_path(case):
    reports=list((case/"original/runs").glob("*_k217_x256_y448/native/report.json"))
    if len(reports)!=1:
        raise ValueError(f"Expected exactly one native result in {case}")
    return reports[0].parent


def registered_metrics(reference, fitted, geometry_translation_nm=0.):
    ref,fit=(load(p,.6) for p in (reference,fitted))
    for k in ("phase_reference","incidence","region_um","wavelength_nm","num_k","actual_orders_nm",
              "lateral_mesh","interfaces_um"):
        if ref.report[k]!=fit.report[k]:
            raise ValueError(f"RCWA settings differ at {k}")
    if ref.modes!=fit.modes or not {(-5,0),(5,0)}<=ref.modes:
        raise ValueError("Missing or incompatible target diffraction orders")
    phase=2*np.pi*np.arange(4096)/4096
    # Reflectance uses a fixed incident-wave phase reference. Moving the sample
    # in +X advances the registered scan in the opposite coordinate.
    target_shift_nm=-geometry_translation_nm
    waves={}
    result=[]
    for pol in ("s","p"):
        a,b=(coefficients(c,pol,c.modes) for c in (ref,fit))
        left=signal(a[0],a[2],phase)
        right=signal(b[0],b[2],phase)
        predicted=signal(a[0],a[2],phase-4*np.pi*target_shift_nm/ref.period[0])
        error=float(np.max(abs(right-predicted)))
        scale=float(np.max(abs(left)))
        phase_read=describe_pair(ref,fit,{(-5,0),(5,0)},{(-5,0),(5,0)},pol,5)
        position=phase_read["pair_shift_nm"]
        result.append({"pol":pol,"actual_position_nm":position,"geometry_translation_nm":geometry_translation_nm,
                       "expected_position_nm":target_shift_nm,
                       "position_error_nm":abs(position-target_shift_nm) if position is not None else None,
                       "curve_error_pct":100*error/scale if scale>1e-14 else None,
                       "reflectance_difference_pp":100*(fit.total[pol]-ref.total[pol]),
                       "max_delta_S":phase_read["max_axial_target_delta_S"]})
        waves.update({pol+"_source":left,pol+"_predicted":predicted,pol+"_output":right})
    return result,waves,phase*ref.period[0]/(4*np.pi)


def record(path, reference, test, target_shift=0.):
    data,waves,x=registered_metrics(reference,test,target_shift)
    geometry=read_json(test.parent.parent.parent/"manifest.json")
    value={"reference":str(reference/"report.json"),"candidate":str(test/"report.json"),
           "z_interfaces":len(geometry["interfaces_um"]),"K":K,"rows":data,
           "passes":all(x["position_error_nm"] is not None and x["position_error_nm"]<=.1
                        and x["curve_error_pct"] is not None and x["curve_error_pct"]<=1. for x in data)}
    write_json(path/"comparison.json",value)
    np.savez_compressed(path/"curves.npz",x_nm=x,**waves)
    print(path.name,data,flush=True)


def compact(case_key, stage):
    case=HERE/"rcwa"/case_key
    refer=native_path(case)
    prior=read_json(case/"original/manifest.json")
    archive=read_json(case/"retained_model/retained.json")
    witness=read_json(HERE/"geometry_matrix"/stage/CASE_TAGS[case_key]/"case.json")
    path=Path(witness.get("evaluated_package_file",witness["package_file"]))
    origin=path.parent
    model=read_json(path)
    if model["source"]["sha256"]!=archive["source_sha256"]:
        raise ValueError("Source and fitted model hashes differ")
    out=case/stage
    out.mkdir(exist_ok=True)
    shutil.copyfile(origin/model["coefficients"],out/model["coefficients"])
    model["rcwa"]["interfaces_um"]["60"]=prior["interfaces_um"]
    model["rcwa"]["source_extent_um"]=archive["zextent_um"]
    path=out/"model.json"
    write_json(path,model)
    geom=generate_compact(path,out/"geometry",512,60,matched=True)
    results=solve(geom,K)
    record(out,refer,results)


def shifted(case_key):
    case=HERE/"rcwa"/case_key
    reference=native_path(case)
    out=case/"x_translation_62p5nm"
    geom=generate_retained(case/"retained_model/retained.json",out/"geometry",shift_nm=62.5)
    test=solve(geom,K)
    record(out,reference,test,62.5)


def build_native(case_key):
    from geometry_matrix import CASE_INPUTS

    rel,_=CASE_INPUTS[CASE_TAGS[case_key]]
    case=HERE/"rcwa"/case_key
    path=case/"retained_model/retained.json"
    if not path.is_file():
        path=archive_retained(ROOT.parent/rel,path.parent)
    g=generate_retained(path,case/"original",tag="native")
    return solve(g,K)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",choices=CASE_TAGS)
    p.add_argument("mode",choices=("reference","before","after","translation"))
    opt=p.parse_args()
    if opt.mode=="translation":
        shifted(opt.case)
    elif opt.mode=="reference":
        build_native(opt.case)
    else:
        compact(opt.case,opt.mode)


if __name__=="__main__":
    main()
