"""Measure generated geometries at the sweep points and render their cross-sections."""

from pathlib import Path

import numpy as np
import shapely

from mark_model import load_model, objects
from rcwa_backend import read_json, write_json


def preview(model_path, budget, folders, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False})

    model, coeff = load_model(model_path)
    a,b,c,d = model["bounds_um"]
    x=np.linspace(a,b,1601)
    full=[]
    fig, axes = plt.subplots(len(folders),2,figsize=(11,2.65*len(folders)),layout="constrained")
    for idx, folder in enumerate(folders):
        config = read_json(Path(folder)/"generation.json")
        m = {**model, "silicon":config["silicon"], "films":config["films"]}
        si, film = objects(m,coeff,budget)
        y_center = m["silicon"]["center_y_um"]
        ys = y_center+np.linspace(-.45,.45,721)*m["silicon"]["length_nm"]/1000.
        y_const = np.full_like(x,y_center)
        z = np.linspace(si.top_um-si.depth_um-.025,si.top_um+.09,150)
        surface = np.array([shapely.contains_xy(si.section(h), x, y_const) for h in z])
        ax, rough = axes[idx]
        if film is not None:
            h1,h2 = film.heights(x, y_const)
            ax.fill_between(x,z[0]*1000,h1*1000,color="#7ebba9")
            ax.fill_between(x,h1*1000,h2*1000,color="#eab366")
        ax.contourf(x,z*1000,surface,levels=[.5,1.01],colors=["#415d79"])
        ax.set(title=Path(folder).name,xlabel="X（µm）",ylabel="Z（nm）",xlim=(a,b),ylim=(z[0]*1000,z[-1]*1000))
        slice_top=si.top_um-.010
        lo,hi = si.bounds[:2]
        lines=shapely.linestrings(np.stack([np.column_stack([np.repeat(lo,len(ys)),ys]),
                                           np.column_stack([np.repeat(hi,len(ys)),ys])],axis=1))
        ler=[]
        for j,poly in enumerate(si.stripes(slice_top),start=1):
            seg=shapely.bounds(shapely.intersection(poly,lines))
            for name,axis in (("L",0),("R",2)):
                edge=seg[:,axis]
                if not np.isfinite(edge).all():
                    raise ValueError("The selected near-top LER interval runs beyond the stripe")
                noise = (edge-np.polyval(np.polyfit(ys,edge,1),ys))*1000
                ler.append({"bar":j,"edge":name,"rms_nm":float(np.sqrt(np.mean(noise**2)))})
                rough.plot(ys,noise,lw=.7)
        rough.set(xlabel="Y（µm）",ylabel="去线性趋势的横向起伏（nm）",title="近顶长边")
        item={"case":Path(folder).name, "near_top_z_nm":slice_top*1000, "edge_ler":ler}
        if film is not None:
            lo_xy,hi_xy=film.heights(np.linspace(a,b,129)[None,:],np.linspace(c,d,225)[:,None])
            item["mean_nitride_thickness_nm"]=1000*float(np.mean(hi_xy-lo_xy))
        full.append(item)
    target=Path(target)
    fig.savefig(target/"sweep_geometry.png",dpi=160)
    plt.close(fig)
    write_json(target/"measured_sweep_geometry.json",full)
