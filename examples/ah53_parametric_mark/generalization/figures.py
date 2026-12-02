"""Plot measured cross-sample geometry and matched native RCWA evidence."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib import font_manager
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from mark_model import load_model,objects
from rcwa_backend import read_json
from sections import mask,polygons
from shapely.geometry import box
from wafer import NativeField

FONT=Path("C:/Windows/Fonts/msyh.ttc")
if FONT.is_file():
    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"font.size":10})
OUT=HERE/"figures"
SOURCE=ROOT.parent/"AH53_Si_300nm_Nonideal/AH53_Si_300nm_Nonideal.vdata"


def draw_contour(ax,p,label,color,ls="-"):
    for i,poly in enumerate(polygons(p)):
        for j,ring in enumerate([poly.exterior,*poly.interiors]):
            x,y=np.asarray(ring.coords).T
            ax.plot(x,y,color=color,lw=1.13,ls=ls,label=label if i==0 and j==0 else None)


def stored_model(stage):
    witness=read_json(HERE/"geometry_matrix"/stage/"rough20"/"case.json")
    path=Path(witness.get("evaluated_package_file",witness["package_file"]))
    model,coeff=load_model(path)
    return objects(model,coeff,512)[0]


def geometry_plot():
    p0,p1=[stored_model(k) for k in ("before","after")]
    f=NativeField(SOURCE)
    fig,ax=plt.subplots(1,3,figsize=(12.2,4.4),layout="constrained")
    cell=box(f.origin[0],f.origin[1],f.upper[0],f.upper[1])
    x,y=[np.r_[o,o+(np.arange(n)+.5)*f.pitch,u] for o,u,n in zip(f.origin[:2],f.upper[:2],f.shape[:2])]
    try:
        for i,(a,z,title) in enumerate(zip(ax,(.490,.490,.240),("(a) 近顶轮廓","(b) 局部长边","(c) 浅沟底水平轮廓"))):
            native=mask(f.sample(z)[...,0],64,x,y,cell)
            for shape,label,color,ls in ((native,"原 VDATA","#1d536b","-"),(p0.section(z),"旧版","#bd6f22","--"),
                                         (p1.section(z),"更新版","#347d56",":")):
                draw_contour(a,shape,label,color,ls)
            a.set(title=title+f" · Z={1000*z:g} nm",xlabel="X（µm）",ylabel="Y（µm）")
            a.grid(alpha=.13)
            if i!=1:
                a.set(xlim=(19.6,28.5),ylim=(-10.5,10.5))
            else:
                a.set(xlim=(21.30,21.98),ylim=(-3.3,3.3))
        ax[0].legend(loc="upper left",frameon=False,fontsize=8)
        fig.savefig(OUT/"geometry_comparison.png",dpi=170)
    finally:
        f.h.close()
        plt.close(fig)


def coating_plot():
    rel="AH53_RCWA_Multifilm_Convergence/process"
    found=("planar_varied","varied")
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.2),layout="constrained",sharey=True)
    colors=["#39586f","#80bfaf","#e5ac59","#f7f8f9"]
    for k,a,label in zip(found,ax,("(a) 填平沟槽后沉积双膜","(b) 双膜沿硅侧壁和沟底覆盖")):
        f=NativeField(ROOT.parent/rel/k/"AH53_films.vdata")
        try:
            y=f.shape[1]//2
            material=[]
            for z in range(f.shape[2]):
                cap=f.ds[z,y,:,:].astype(float)
                fractions=np.diff(np.c_[np.zeros(len(cap)),cap,np.full(len(cap),128.)],axis=1)
                material.append(np.argmax(fractions,axis=1))
            a.imshow(np.array(material),extent=(f.origin[0],f.upper[0],f.origin[2]*1000,f.upper[2]*1000),
                     cmap=ListedColormap(colors),
                     interpolation="nearest",aspect="auto",origin="lower",vmin=-.5,vmax=3.5)
            a.set(xlim=(19.4,28.7),ylim=(145,625),title=label,xlabel="X（µm）")
        finally:
            f.h.close()
    ax[0].set_ylabel("Z（nm）")
    ax[0].legend(handles=[Patch(facecolor=c,edgecolor="#62727a",label=n)
                          for c,n in zip(colors,("硅","氧化硅","氮化硅","空气"))],
                 loc="lower left",frameon=True,ncol=2,fontsize=8)
    fig.savefig(OUT/"coating_cross_sections.png",dpi=170)
    plt.close(fig)


def optics_plot():
    folders=[p.parent for p in (HERE/"rcwa").glob("*/*/comparison.json")]
    rows=[]
    for out in sorted(folders):
        if "translation" in out.name:
            continue
        q=read_json(out/"comparison.json")
        item=[max(float(r[key]) for r in q["rows"]) for key in ("position_error_nm","curve_error_pct")]
        case={"strong20":"强粗糙","finish025_10":"末刻比 0.25","ideal20":"理想条纹"}.get(out.parent.name,out.parent.name)
        rows.append((case+(" · 旧版" if out.name=="before" else " · 更新版"),*item))
    if not rows:
        return
    fig,axes=plt.subplots(1,2,figsize=(9.6,max(3.6,len(rows)*.42)),layout="constrained",sharey=True)
    for i,(a,label,limit) in enumerate(zip(axes,("等效位置误差（nm）","固定原点的曲线误差（%）"),(.1,1)),start=1):
        y=np.arange(len(rows))
        values=[r[i] for r in rows]
        a.barh(y,values,color=["#8da9b2" if "旧版" in r[0] else "#267e6d" for r in rows])
        a.axvline(limit,color="#b56534",lw=1.5,ls="--",label="试验门槛")
        a.set(xlabel=label,yticks=y,yticklabels=[r[0] for r in rows],title=f"({'ab'[i-1]}) {label.split('（')[0]}")
        a.grid(axis="x",alpha=.15)
        for yy,val in zip(y,values):
            a.annotate(f"{val:.4g}",(val,yy),xytext=(3,0),textcoords="offset points",va="center",fontsize=8)
        a.set_xlim(0,1.22*max(limit,*values))
        a.legend(loc="upper right",frameon=False,fontsize=8)
    fig.savefig(OUT/"rcwa_comparison.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    coating_plot()
    geometry_plot()
    optics_plot()
