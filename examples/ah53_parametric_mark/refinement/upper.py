"""Offline test of a compact height-local fit conditioned on native upper wall measurements."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.fft import dct, idct
from scipy.interpolate import PchipInterpolator
from shapely.geometry import LineString

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from mark_model import load_model, objects
from silicon import LONG_POINTS, crossing, detrend, HOLDOUT
from cache import NativeField
from caps import repair_caps


def eval_model(model, z, observations, y):
    side_model = []
    for polygon in model.stripes(z):
        enc = [polygon.intersection(LineString([(16.,v),(32.,v)])).bounds for v in y]
        side_model.append(np.array(enc)[:,[0,2]].T)
    pred=np.array(side_model)
    mean_err=np.mean(pred-observations,axis=-1)*1000
    rr=detrend(observations,y)*1000
    dr=detrend(pred,y)*1000
    both=np.concatenate((rr.reshape(-1,rr.shape[-1]),dr.reshape(-1,dr.shape[-1])),axis=0)
    standard=both.std(axis=1)
    centered=both-both.mean(axis=1,keepdims=True)
    corr=np.mean(np.sum(centered[:6]*centered[6:],axis=1)/both.shape[-1]
                 /np.maximum(standard[:6]*standard[6:],1e-15))
    return dict(native_rms_nm=float(np.sqrt(np.mean(rr**2))),
                model_rms_nm=float(np.sqrt(np.mean(dr**2))),
                spatial_correlation=float(corr),
                raw_edge_rmse_nm=float(1000*np.sqrt(np.mean((pred-observations)**2))),
                max_edge_mean_error_nm=float(np.max(np.abs(mean_err))))


def main():
    native = HERE.parent/"AH53_LowLER_Process/cases/pr05_grid10_finish075/AH53.vdata"
    model, coeff = load_model(HERE/"refined_calibration/model.json")
    base, _ = objects(model, coeff, 512)
    z = np.array([.305,.320,.350,.380,.415,.450,.475,.490,.4994])
    f=NativeField(native)
    x,y=[f.origin[i]+(np.arange(f.shape[i])+.5)*f.pitch for i in (0,1)]
    keep=np.logical_and.reduce([(y<a)|(y>b) for a,b in HOLDOUT])
    valid=np.abs(y)<=8.98
    y_plot=y[valid][::4]
    z_train_samples=[]
    zs_points=[]
    for h in z:
        arr=f.sample(h)[...,0]
        traces=np.array([[crossing(arr,x,center,rev) for rev in (False,True)] for center in base.centers])
        tr=np.array([[np.interp(y_plot,y[good],edge[good]) for edge in bar
                      for good in [np.isfinite(edge)]] for bar in traces])
        zs_points.append(tr)
        cur=[]
        ends=base.end(h)
        for i, side in enumerate(traces):
            row=[]
            for j, edge in enumerate(side):
                yq=ends[i,0,0 if j==0 else -1]+(ends[i,1,0 if j==0 else -1]-ends[i,0,0 if j==0 else -1])*base.y_fraction
                good=np.isfinite(edge)&keep
                row.append(np.interp(yq,y[good],edge[good])-base.centers[i])
            cur.append(row)
        z_train_samples.append(cur)
    f.h.close()
    traces=np.array(z_train_samples)
    fft=dct(traces,axis=-1,norm="ortho")
    means=fft[...,0,None].copy()
    fft[...,0]=0.
    print("production",[(round(h*1000),eval_model(base,h,t,y_plot)) for h,t in zip(z,zs_points) if h in (.350,.450,.490)])

    result={}
    for budget in (64,256,512):
        repaired,_=objects(model,coeff,budget)
        repair_caps(repaired,coeff)
        q=repaired.z_src
        a=.78
        fraction=2*repaired.y_fraction-1
        half_open=abs(fraction)<.90
        def remove_local_trend(data):
            training=data[...,half_open]
            coord=fraction[half_open]
            return data - training.mean(axis=-1,keepdims=True) - np.sum(training*coord,axis=-1,keepdims=True)/np.sum(coord**2)*fraction
        lowdim_ler=remove_local_trend(repaired.long(z))
        native_ler=remove_local_trend(traces.transpose(1,2,0,3))
        def rms(data):
            return np.sqrt(np.mean(data[...,half_open]**2,axis=-1))
        scale=np.minimum(1,rms(native_ler)/np.maximum(rms(lowdim_ler),1e-13))
        t=np.clip((q-.30)/.042,0.,1.)
        factor = PchipInterpolator(z,scale,axis=2)(np.clip(q,z.min(),z.max()))
        resid=remove_local_trend(repaired.long(q))
        # Preserve means and slopes of the measured long-edge window. The
        # near-end weights retain a continuous join to the independently fitted caps.
        end=np.clip((.998-abs(fraction))/.06,0.,1.)
        w=(t*t*(3-2*t))[None,None,:,None]*(end*end*(3-2*end))[None,None,None,:]
        fixed=repaired.long(q)-w*(1-factor[...,None])*resid
        repaired.long=PchipInterpolator(q,fixed,axis=2)
        result[str(budget)]=[(round(h*1000),eval_model(repaired,h,t,y_plot)) for h,t in zip(z,zs_points) if h in (.350,.450,.490)]
        print(budget,result[str(budget)],flush=True)
    (HERE/"refinement/upper_audit.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
