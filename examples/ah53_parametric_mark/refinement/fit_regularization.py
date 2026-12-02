"""Calibrate the optional replay correction using only the training part of the upper walls."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import LineString

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from mark_model import load_model, objects
from cache import NativeField
from silicon import HOLDOUT, crossing, detrend


def calibrate(source, model_path, out):
    model,coeff=load_model(model_path)
    if model["silicon"].get("upper_wall_regularization"):
        raise ValueError("Use the cap-regularized base model before fitting the optional wall correction")
    silicon,_=objects(model,coeff,512)
    field=NativeField(source)
    try:
        x,y=[field.origin[i]+(np.arange(field.shape[i])+.5)*field.pitch for i in (0,1)]
        yr=y-silicon.y0
        interior = abs(yr) <= .45*silicon.length
        for low,high in HOLDOUT:
            interior &= (yr<low)|(yr>high)
        j=np.flatnonzero(interior)[::2]
        y_fit=y[j]
        lower,upper=(float(v) for v in silicon.bounds[:2])
        z0=silicon.top_um-silicon.depth_um
        z=z0+silicon.depth_um*np.array([.5,5/6,29/30])
        scale=[]
        raw_levels=[]
        generated_levels=[]
        for h in z:
            source_field=field.sample(h)[j,:,0]
            reference=np.array([[crossing(source_field,x,c,rev) for rev in (False,True)] for c in silicon.centers])
            predicted=np.array([np.array([p.intersection(LineString([(lower,y),(upper,y)])).bounds
                                          for y in y_fit])[:,[0,2]].T for p in silicon.stripes(h)])
            if not np.isfinite(reference).all() or not np.isfinite(predicted).all():
                raise ValueError("Training window did not intersect both sides of each stripe")
            target=np.sqrt(np.mean(detrend(reference,y_fit)**2))
            actual=np.sqrt(np.mean(detrend(predicted,y_fit)**2))
            raw_levels.append(float(target*1000))
            generated_levels.append(float(actual*1000))
            scale.append(float(np.clip(target/max(actual,1e-15),0,1)))
    finally:
        field.h.close()
    coeff["si_upper_wall_calibration_z"]=z
    coeff["si_upper_wall_scale"]=np.array(scale)
    out.mkdir(parents=True,exist_ok=True)
    destination=out/model["coefficients"]
    np.savez_compressed(destination,**coeff)
    model["silicon"]["upper_wall_regularization"]=True
    model["coefficient_sha256"]=hashlib.sha256(destination.read_bytes()).hexdigest()
    (out/"model.json").write_text(json.dumps(model,indent=2),encoding="utf-8")
    base=json.loads((model_path.parent/"fit_audit.json").read_text(encoding="utf-8"))
    base["silicon"]["modal_budget_partition"]["512"]["end_caps"]-=len(scale)
    base["silicon"]["modal_budget_partition"]["512"]["upper_wall_scale"]=len(scale)
    base["silicon"]["upper_wall_scale"]=dict(z_nm=(z*1000).tolist(),scale=scale,
            source_training_rms_nm=raw_levels,original_model_training_rms_nm=generated_levels,
            holdout_y_um=[[silicon.y0+a,silicon.y0+b] for a,b in HOLDOUT],training_rows=len(j))
    base["package_bytes"]=destination.stat().st_size+(out/"model.json").stat().st_size
    (out/"fit_audit.json").write_text(json.dumps(base,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("base_model",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    calibrate(args.source,args.base_model,args.out)
