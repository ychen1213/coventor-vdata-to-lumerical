"""Independently test suppression of cross-depth ringing in narrow finite end caps."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
from shapely.geometry import LineString

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from mark_model import load_model, objects
from cache import NativeField
from silicon import crossing, detrend


def repair_caps(model, coeff, cutoff=(.28,.33), factor=0.):
    z = model.z_src
    mean = (PchipInterpolator(coeff["si_profile_z"],coeff["si_end_profile"],axis=1)(z)[None,:,:,None]
            + PchipInterpolator(coeff["si_stripe_z"],coeff["si_end_offset"],axis=2)(z)[...,None])
    t = np.clip((z-cutoff[0])/(cutoff[1]-cutoff[0]),0.,1.)
    weight = (1-(1-factor)*t**2*(3-2*t))[None,None,:,None]
    model.end=PchipInterpolator(z,mean+(model.end(z)-mean)*weight,axis=2)
    return model


def core_fit(field, model, zlevels):
    x,y=[field.origin[i]+(np.arange(field.shape[i])+.5)*field.pitch for i in (0,1)]
    result=[]
    for z in zlevels:
        f = field.sample(z)[...,0]
        for i,(poly,xc) in enumerate(zip(model.stripes(z),model.centers),1):
            for direction,rev in (("lower",False),("upper",True)):
                outer = crossing(f.T,y,model.y0,rev)
                xuse = x[abs(x-xc)<.46*model.width]
                reference=np.interp(xuse,x,outer)
                section=[poly.intersection(LineString([(v,-14.),(v,14.)])).bounds for v in xuse]
                plotted=np.asarray(section)[:,3 if rev else 1]
                valid=np.isfinite(reference)&np.isfinite(plotted)
                if not valid.any():
                    raise ValueError("No matched cap coordinates")
                diff=(plotted[valid]-reference[valid])*1000
                result.append(dict(z_nm=round(1000*z),bar=i,end=direction,
                                   rms_nm=float(np.sqrt(np.mean(diff**2))),maximum_nm=float(np.max(abs(diff)))))
    return result


def main():
    raw = NativeField(HERE.parent/"AH53_LowLER_Process/cases/pr05_grid10_finish075/AH53.vdata")
    model,coeff=load_model(HERE/"refined_calibration/model.json")
    a,_=objects(model,coeff,512); b,_=objects(model,coeff,512)
    levels=(.32,.35,.45,.49,.499)
    repaired=repair_caps(b,coeff)
    for z in np.linspace(.202,.499,90):
        assert repaired.section(z).is_valid
    d={"before":core_fit(raw,a,levels),"after":core_fit(raw,repaired,levels)}
    for key,case in d.items():
        for z in levels:
            rows=[v for v in case if v["z_nm"]==round(1000*z)]
            print(key,round(1000*z),max(v["maximum_nm"] for v in rows),np.sqrt(np.mean([v["rms_nm"]**2 for v in rows])),flush=True)
    (HERE/"refinement/caps_audit.json").write_text(json.dumps(d,indent=2))


if __name__=="__main__":
    main()
