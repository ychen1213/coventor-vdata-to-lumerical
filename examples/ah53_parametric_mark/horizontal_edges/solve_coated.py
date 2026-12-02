"""Compare the exported three-material package with its existing matched native RCWA run."""
import argparse
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(ROOT/"generalization")]
from rcwa_matrix import native_path,record
from rcwa_backend import read_json,solve,write_json
from horizontal_model import generate


def run(tolerance):
    case=ROOT/"generalization/rcwa/conformal10"
    tag=f"xy_{tolerance:g}nm".replace(".","p")
    out=HERE/"optics/conformal10"/tag
    model=HERE/"packages/conformal/horizontal.json"
    geometry=generate(model,out/"geometry",simplify_nm=tolerance,ler_scale=1.,width_delta_nm=0.,smooth_nm=200.)
    prior=read_json(case/"original/manifest.json")
    if (read_json(model)["source_sha256"]!=read_json(case/"retained_model/retained.json")["source_sha256"]
            or geometry["interfaces_um"]!=prior["interfaces_um"] or geometry["case"]!=prior["case"]):
        raise ValueError("Optical geometries do not share the same voxel source, domain and layer positions")
    result=solve(geometry,217)
    record(out,native_path(case),result)
    comparison=read_json(out/"comparison.json")
    for key,field in (("vertices","vertex_count"),("partition_bytes","partition_bytes")):
        comparison[key]=sum(item[field] for item in geometry["source"]["groups"].values())
        comparison["native_"+key]=sum(item[field] for item in prior["source"]["groups"].values())
    write_json(out/"comparison.json",comparison)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--tolerance",type=float,default=.5)
    run(parser.parse_args().tolerance)
