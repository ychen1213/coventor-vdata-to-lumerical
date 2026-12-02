"""Render horizontal edge and profile editing evidence from independently exported traces."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"font.size":11,
                     "axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":"white"})
ink="#183536"
green="#007f6e"
red="#b44a22"


def overview():
    fig,axs=plt.subplots(1,3,figsize=(12,4.5),sharex=True)
    for i,(ax,height) in enumerate(zip(axs,(240,350,490))):
        with np.load(HERE/"overlays"/f"rough20_{height}.npz") as curves:
            for key,color,style in (("native",green,"-"),("previous",red,"--")):
                xy=curves[key]
                visible=(xy[:,1]>=-3.6)&(xy[:,1]<=-.4)&(xy[:,0]>24.3)&(xy[:,0]<25.65)
                v=xy.copy()
                v[~visible]=np.nan
                ax.plot(v[:,1],(v[:,0]-24.8)*1000,style,lw=2,color=color)
            xy=curves["full"]
            for y in np.arange(-3.5,-.49,.16):
                keep=xy[(np.abs(xy[:,1]-y)<.035)&(xy[:,0]>24.3)&(xy[:,0]<25.65)]
                if len(keep):
                    p=keep[np.argmin(abs(keep[:,1]-y))]
                    ax.scatter(p[1],(p[0]-24.8)*1000,s=10,color=ink,zorder=4)
        ax.set(xlim=(-3.5,-.5),ylim=((-120,490) if i==0 else (-130,85)),xlabel="沿硅条的位置 Y（µm）")
        ax.set_title(f"({chr(97+i)})   Z = {height} nm",loc="left",fontweight="bold")
        ax.grid(alpha=.19)
    axs[0].set_ylabel("边缘位置 X 相对 24.8 µm 的偏移（nm）")
    fig.legend([Line2D([0],[0],color=green,lw=2),Line2D([0],[0],color=red,ls="--",lw=2),
                Line2D([0],[0],marker="o",ls="",color=ink,ms=4)],
               ["体素参照边缘","上一版紧凑模型","新模型（沿重合边缘间隔标点）"],
               loc="lower center",ncol=3,frameon=False)
    fig.subplots_adjust(left=.08,bottom=.24,top=.89,right=.99,wspace=.33)
    fig.savefig(HERE/"edges_at_three_heights.png",dpi=165)
    plt.close(fig)


def wall_changes():
    with np.load(HERE/"edited_edge_350.npz") as d:
        y=d["y"]
        # Third trace is the left edge of the middle silicon stripe.
        i=2
        a,b,c=(d[k][i] for k in ("original","half","base"))
    use=(y>-3.5)&(y<.5)
    fig,ax=plt.subplots(figsize=(8.4,3.6))
    for values,color,label,ls in ((a,green,"原始边缘","-"),(c,"#78898d","沿 Y 平滑的基线",":"),
                                  (b,red,"残差乘 0.5 后的边缘","--")):
        ax.plot(y[use],(values[use]-23.2)*1000,color=color,lw=2,ls=ls,label=label)
    ax.set(xlabel="沿硅条的位置 Y（µm）",ylabel="X 相对 23.2 µm 的偏移（nm）")
    ax.grid(alpha=.19)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.23),ncol=3,frameon=False)
    fig.subplots_adjust(left=.135,bottom=.31,top=.96,right=.98)
    fig.savefig(HERE/"edited_edge.png",dpi=160)
    plt.close(fig)

if __name__=="__main__":
    overview()
    wall_changes()
