"""Compare earlier compact geometry and offline edge profiles to native horizontal VDATA cuts."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
import shapely
from shapely import STRtree

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from mark_model import load_model, objects
from rcwa_backend import film_coordinates, film_polygons
from sections import mask, polygons
from wafer import NativeField


def lines(g):
    if g.is_empty:
        return []
    if g.geom_type in ("LineString","LinearRing"):
        return [g] if g.length>1e-12 else []
    return [p for child in getattr(g,"geoms",[]) for p in lines(child)]


def trace(g):
    """Uniform samples at <=20 nm on each component, exact distance to target line segments."""
    samples=[]
    segments=[]
    for ln in lines(g):
        a=np.asarray(ln.coords)
        lengths=np.linalg.norm(np.diff(a,axis=0),axis=1)
        pos=lengths>0
        if not pos.any():
            continue
        segs=np.stack([a[:-1][pos],a[1:][pos]],axis=1)
        cumulative=np.r_[0.,np.cumsum(lengths[pos])]
        d=np.linspace(0.,cumulative[-1],1+int(np.ceil(cumulative[-1]/.02)))
        i=np.minimum(np.searchsorted(cumulative,d,side="right")-1,len(segs)-1)
        t=(d-cumulative[i])/(cumulative[i+1]-cumulative[i])
        samples.append(segs[i,0]+t[:,None]*(segs[i,1]-segs[i,0]))
        segments.append(segs)
    if samples:
        return shapely.points(np.concatenate(samples)),STRtree(shapely.linestrings(np.concatenate(segments)))


def direction(a,b):
    _,d=b[1].query_nearest(a[0],all_matches=False,return_distance=True)
    d*=1000
    return np.array([np.quantile(d,.95),np.sqrt(np.mean(d**2)),d.max()])


def topology(g):
    parts=polygons(g)
    return len(parts),sum(len(p.interiors) for p in parts)


def compare(native,test,a,b,native_trace):
    c,h=topology(native)
    tc,th=topology(test)
    v=dict(native_components=c,native_holes=h,model_components=tc,model_holes=th,
           native_area_um2=native.area,model_area_um2=test.area,xor_um2=native.symmetric_difference(test).area,
           p95_nm=None,rms_nm=None,max_nm=None)
    if a.is_empty or b.is_empty:
        v["boundary_status"]=("both_absent" if a.is_empty and b.is_empty else "native_absent" if a.is_empty else "model_absent")
        return v,native_trace
    v["boundary_status"]="comparable"
    if a.equals_exact(b,0):
        q=np.zeros(3)
    else:
        native_trace=native_trace if native_trace is not None else trace(a)
        test_trace=trace(b)
        if native_trace is None or test_trace is None:
            v["boundary_status"]="degenerate"
            return v,native_trace
        q=np.maximum(direction(native_trace,test_trace),direction(test_trace,native_trace))
    v.update(zip(("p95_nm","rms_nm","max_nm"),q))
    return v,native_trace


def vertices(g):
    a=[np.vstack([np.asarray(p.coords),np.full((1,2),np.nan)]) for p in lines(g)]
    return np.concatenate(a) if a else np.empty((0,2))


def write_rows(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def run(case,ch,names):
    meta=json.loads((ROOT/"generalization/geometry_matrix/after"/case/"case.json").read_text(encoding="utf8"))
    prev,coeff=load_model(meta["package_file"])
    si,film=objects(prev,coeff,512)
    field=NativeField(meta["source"])
    try:
        x,y=[np.r_[o,o+(np.arange(n)+.5)*field.pitch,u] for o,n,u in zip(field.origin[:2],field.shape[:2],field.upper[:2])]
        cell=shapely.box(x[0],y[0],x[-1],y[-1])
        inner=cell.buffer(-.24*field.pitch)
        if ch==0:
            heights=list(np.arange(210,491,10)) if field.pitch>.015 else list(np.arange(205,496,10))
            heights=sorted(set(heights)|{220,227,230,235,240,250,260,310,350,450,475,490})
            old=si.section
        else:
            heights=([535,538,539,539.5,540,540.5,541,542,545] if ch==1 else
                     [565,568,569,569.5,570,570.5,571,571.5,572,572.5,575])
            if "previous" in names:
                fx,fy=film_coordinates(prev["bounds_um"])
                ht=film.heights(fx[None,:],fy[:,None])[ch-1]
                old=lambda z: film_polygons(ht,z,fx,fy,cell)
        makers={}
        for name in names:
            if name=="previous":
                makers[name]=old
                continue
            from edge_profiles import EdgeProfiles
            path=HERE/"packages"/case/((name if not ch else name+"_ch"+str(ch))+".npz")
            path.parent.mkdir(exist_ok=True,parents=True)
            if not path.is_file():
                EdgeProfiles.fit(field,channel=ch,z_stride=1 if name=="full" else 2).save(path)
            ed=EdgeProfiles.load(path)
            expected_stride=1 if name=="full" else 2
            if ed.source_sha256!=meta["source_sha256"] or ed.channel!=ch or ed.z_stride!=expected_stride:
                raise ValueError(f"Existing profile belongs to a different source, channel or anchor spacing: {path}")
            makers[name]=ed.section
            print(case,ch,name,path.stat().st_size,flush=True)
        rows=[]
        for height in heights:
            z=float(height)/1000
            q=(z-field.origin[2])/field.pitch-.5
            k=int(round(q))
            split=("interpolated" if abs(k-q)>1e-7 else "heldout_native" if k%2 and k!=field.shape[2]-1 else "anchor")
            native=mask(field.sample(z)[...,ch],64,x,y,cell)
            a=native.boundary.intersection(inner)
            ref=None
            for name,make in makers.items():
                test=make(z)
                b=test.boundary.intersection(inner)
                vals,ref=compare(native,test,a,b,ref)
                rows.append(dict(case=case,channel=ch,z_nm=height,split=split,model=name,**vals))
                if ch==0 and case=="rough20" and height in (227,230,240,250,350,490):
                    pf=HERE/"overlays"/f"{case}_{height}_{name}.npz"
                    pf.parent.mkdir(exist_ok=True)
                    np.savez_compressed(pf,native=vertices(a),model=vertices(b))
        for name in names:
            write_rows(HERE/"rows"/f"{case}_ch{ch}_{name}.csv",[r for r in rows if r["model"]==name])
        print("done",case,ch,names,len(rows),flush=True)
    finally:
        field.h.close()


def assemble():
    rows=[]
    for p in sorted((HERE/"rows").glob("*.csv")):
        with p.open(newline="",encoding="utf8") as f:
            rows.extend(csv.DictReader(f))
    if rows:
        write_rows(HERE/"plane_metrics.csv",rows)
        grouped=[]
        for case,ch,method in sorted({(r["case"],r["channel"],r["model"]) for r in rows}):
            selected=[r for r in rows if (r["case"],r["channel"],r["model"])==(case,ch,method)]
            comparable=[r for r in selected if r["boundary_status"]=="comparable"]
            worst=max(comparable,key=lambda r:float(r["p95_nm"]),default=None)
            grouped.append(dict(case=case,channel=ch,model=method,planes=len(selected),comparable=len(comparable),
                                both_absent=sum(r["boundary_status"]=="both_absent" for r in selected),
                                only_one_boundary=sum(r["boundary_status"] in ("model_absent","native_absent") for r in selected),
                                topology_failures=sum((r["native_components"],r["native_holes"])!=(r["model_components"],r["model_holes"]) for r in selected),
                                max_xor_um2=max(float(r["xor_um2"]) for r in selected),
                                worst_p95_nm=float(worst["p95_nm"]) if worst else None,
                                worst_p95_z_nm=float(worst["z_nm"]) if worst else None))
        write_rows(HERE/"metric_summary.csv",grouped)
    for z in (227,230,240,250,350,490):
        arrays={}
        for name in ("previous","full","stride2"):
            p=HERE/"overlays"/f"rough20_{z}_{name}.npz"
            if p.is_file():
                with np.load(p) as data:
                    arrays["native"]=data["native"]
                    arrays[name]=data["model"]
        if arrays:
            np.savez_compressed(HERE/"overlays"/f"rough20_{z}.npz",**arrays)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cases",nargs="+",default=["rough20","low25_10","ideal20","planar_anchor"])
    cli.add_argument("--channels",type=int,nargs="+",default=[0])
    cli.add_argument("--models",choices=["previous","full","stride2"],nargs="+",default=["previous","full","stride2"])
    cli.add_argument("--assemble",action="store_true")
    args=cli.parse_args()
    if args.assemble:
        assemble()
    else:
        for case in args.cases:
            for channel in args.channels:
                run(case,channel,args.models)
