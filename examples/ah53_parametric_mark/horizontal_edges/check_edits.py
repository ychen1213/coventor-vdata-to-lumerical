"""Check real wall edits from regenerated polygons using independent horizontal line intersections."""
import sys
from pathlib import Path
import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from horizontal_model import open_model,sections
from rcwa_backend import write_json


def traces(p,ys,centers):
    result=[]
    for c in centers:
        left=np.column_stack((np.full(ys.shape,c-1.15),ys))
        right=np.column_stack((np.full(ys.shape,c+1.15),ys))
        lines=shapely.linestrings(np.stack([left,right],axis=1))
        bounds=shapely.bounds(shapely.intersection(lines,p))
        if not np.isfinite(bounds).all():
            raise ValueError("Unexpected open metrology scanline")
        result.extend([bounds[:,0],bounds[:,2]])
    return np.array(result)


def check():
    results={}
    for name in ("strong","planar"):
        model,profiles=open_model(HERE/"packages"/name/"horizontal.json")
        centers=model["layout"]["bar_centers_x_um"]
        pitch=profiles[0].pitch
        ys=profiles[0].y[1:-1]
        ys=ys[np.abs(ys)<9.]
        use=np.abs(ys)<=8.
        rows=[]
        for height in (240,300,350,420,490):
            z=height/1000
            base=sections(model,profiles,z)
            half=sections(model,profiles,z,ler_scale=.5)
            wider=sections(model,profiles,z,width_delta_nm=10.)
            metric=dict(z_nm=height,unchanged_half=half[0].equals(base[0]),
                        unchanged_width=wider[0].equals(base[0]),
                        unchanged_film_channels=all(half[ch].equals(base[ch]) and wider[ch].equals(base[ch])
                                                    for ch in profiles if ch))
            if height in (300,350,420):
                native,small,large=(traces(g[0],ys,centers) for g in (base,half,wider))
                smoothed=gaussian_filter1d(native,.2/pitch,axis=1,mode="nearest")
                def rms(values):
                    return np.sqrt(np.mean(values[:,use]**2,axis=1))
                new_mean=gaussian_filter1d(small,.2/pitch,axis=1,mode="nearest")
                error=(small-.5*(native+smoothed))*1000
                gained_width=(large[1::2]-large[::2])-(native[1::2]-native[::2])
                metric.update(native_short_rms_nm=(1000*rms(native-smoothed)).tolist(),
                              edited_short_rms_nm=(1000*rms(small-new_mean)).tolist(),
                              applied_target_p95_nm=float(np.percentile(np.abs(error[:,use]),95)),
                              measured_width_delta_median_nm=float(np.median(gained_width[:,use])*1000),
                              measured_width_delta_p95_abs_error_nm=float(np.percentile(np.abs(gained_width[:,use]*1000-10),95)))
                if name=="strong" and height==350:
                    np.savez_compressed(HERE/"edited_edge_350.npz",y=ys,original=native,half=small,wide=large,base=smoothed)
            rows.append(metric)
        results[name]=rows
    write_json(HERE/"wall_edits.json",results)


if __name__=="__main__":
    check()
