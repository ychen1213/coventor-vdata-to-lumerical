"""Audit the actual Lumerical MAT polygons against retained VDATA layer contours."""

import argparse
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import shapely
from shapely.affinity import translate
from shapely.geometry import Polygon, box

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from retained import section_objects


def rows(path):
    with h5py.File(path,"r") as f:
        vertices=f["v"][:].T*1e6
        offsets=f["o"][:].ravel().astype(int)-1
        indices=f["m"][:].ravel().astype(int)-1
        ends=f["zv"][:].T*1e6
    return [(int(i),float(lo),float(hi),Polygon(vertices[a:b]))
            for i,(lo,hi),a,b in zip(indices,ends,offsets[:-1],offsets[1:])]


def verify(path,folder):
    start=time.perf_counter()
    package,expected=section_objects(path)
    data=json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    all_rows=[r for group in ("silicon","films") if (folder/group/"partition.mat").is_file()
              for r in rows(folder/group/"partition.mat")]
    plane=np.asarray(data["interfaces_um"])
    z=(np.r_[data["case"]["bounds_um"][4],plane[:-1]]+plane)/2
    if len(z)!=len(package["interfaces_um"]):
        raise ValueError("Generated layers do not match number of archived sections")
    shifts=data["source"]["edits"]
    dx=shifts["shift_nm"]/1000.
    if shifts["edge_offset_nm"] or shifts["depth_scale"]!=1:
        raise ValueError("The independent audit supports exact replay and rigid X translation")
    channels=package["layer_channels"]
    x0,x1,y0,y1=package["bounds_xy_um"]
    cell=box(x0,y0,x1,y1)
    period=x1-x0
    valid={"max_area_abs_diff_um2":0., "max_symmetric_diff_um2":0.}
    invalid_count=0
    precision=1e-10
    for i,zmid in enumerate(z):
        for j,ch in enumerate(channels):
            expected_shape=expected[len(channels)*i+j]
            if dx:
                offsets = (dx-period,dx,dx+period)
                expected_shape=shapely.union_all(
                    [translate(expected_shape,xoff=a).intersection(cell) for a in offsets])
            polygons=[p for material,lo,hi,p in all_rows if material==ch and lo<zmid<hi]
            invalid_count+=sum(not p.is_valid for p in polygons)
            active=shapely.union_all([shapely.set_precision(shapely.make_valid(p),precision) for p in polygons])
            expected_shape=shapely.set_precision(shapely.make_valid(expected_shape),precision)
            valid["max_area_abs_diff_um2"]=max(valid["max_area_abs_diff_um2"],abs(active.area-expected_shape.area))
            valid["max_symmetric_diff_um2"]=max(valid["max_symmetric_diff_um2"],active.symmetric_difference(expected_shape).area)
    return dict(geometry=str(folder),source_sha256=package["source_sha256"],layers=int(len(z)),
                materials=package["roles"],translation_x_nm=shifts["shift_nm"],
                invalid_polygon_rows=invalid_count,grid_snap_used_for_measurement_um=precision,
                **valid,wall_s=time.perf_counter()-start)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path,default=HERE,nargs="?")
    args=p.parse_args()
    root=args.root.resolve()
    tasks=[
        (root/"retained_challenge"/name/"package/retained.json",root/"retained_challenge"/name/"geometry")
        for name in ("wide_12_stripes","local_recess","irregular_synthetic")
    ]
    tasks.extend([(root/"rcwa"/name/"retained_model/retained.json",root/"rcwa"/name/"original") for name in
                  ("strong20","finish025_10","conformal10","ideal20")])
    tasks.extend([(root/"rcwa"/name/"retained_model/retained.json",root/"rcwa"/name/"x_translation_62p5nm/geometry")
                  for name in ("strong20","conformal10")])
    checked=[]
    for package,geometry in tasks:
        if package.is_file() and (geometry/"manifest.json").is_file():
            result=verify(package,geometry)
            print(json.dumps(result,ensure_ascii=False),flush=True)
            checked.append(result)
    (root/"retained_geometry_check.json").write_text(json.dumps(checked,indent=2,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    main()
