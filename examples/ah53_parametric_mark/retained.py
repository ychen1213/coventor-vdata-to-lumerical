"""Preserve sampled VDATA layer contours and apply explicit geometric parameters."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import shapely
from shapely.affinity import translate
from shapely.geometry import box

from rcwa_backend import read_json, solve, write_json


def choose_planes(field, step_nm, *, allow_finite=False):
    if step_nm<=0:
        raise ValueError("A positive reference slab thickness is required")
    first = last = None
    for k in range(field.shape[2]):
        a=field.ds[k]
        if first is None and not np.all(a[...,0]==128):
            first=k
        if np.any(a[...,2]>0):
            last=k
    if first is None or last is None or (first==0 and not allow_finite):
        raise ValueError("RCWA reference needs a solid silicon substrate and a patterned surface")
    origin=float(field.origin[2])
    pitch=float(field.pitch)
    lower=origin+max(.065,min(first*pitch*.45,.14)) if first else origin-.060
    transition_lo=origin+max(first-1,0)*pitch
    transition_hi=origin+(last+1)*pitch
    upper=transition_hi+max(.060,2*pitch)
    edges=transition_lo+np.arange(int(np.ceil((transition_hi-transition_lo)*1000/step_nm))+1)*step_nm/1000
    inside=edges[(edges>transition_lo+1e-10)&(edges<transition_hi-1e-10)]
    planes=np.round(np.r_[lower,transition_lo,inside,transition_hi,upper],12)
    if np.any(np.diff(planes)<=0):
        raise ValueError("The source grid has insufficient bulk below the etched region")
    return planes, (origin if first else origin-.120,upper+.06), (transition_lo,transition_hi)


def archive(source, out, step_nm=10., interfaces=None, extent=None):
    from sections import mask
    from wafer import NativeField

    source=Path(source).resolve()
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    field=NativeField(source)
    try:
        auto_planes, auto_extent, feature = choose_planes(field,step_nm,allow_finite=True)
        planes=auto_planes if interfaces is None else np.asarray(interfaces,float)
        bounds=[float(v) for v in (field.origin[0],field.upper[0],field.origin[1],field.upper[1])]
        zextent=auto_extent if extent is None else extent
        if len(planes)<2 or not (zextent[0]<planes[0]<planes[-1]<zextent[1]) or np.any(np.diff(planes)<=0):
            raise ValueError("Interface list must be ordered and lie in the simulation extent")
        cell=box(bounds[0],bounds[2],bounds[1],bounds[3])
        x,y=[np.r_[o,o+(np.arange(n)+.5)*field.pitch,u]
             for o,u,n in zip(field.origin[:2],field.upper[:2],field.shape[:2])]
        indices=[0]+([1] if "oxide" in field.meta["roles"] else [])+([2] if "nitride" in field.meta["roles"] else [])
        entries=[]
        for lo,hi in zip(np.r_[zextent[0],planes[:-1]],planes):
            mid=(lo+hi)/2
            if mid>field.upper[2] or mid<field.origin[2]:
                shapes=[shapely.Polygon()]*3
            else:
                a=field.sample(mid)
                if np.array_equal(a[...,0],a[...,2]):
                    si=mask(a[...,0],64,x,y,cell)
                    shapes=[si,si,si]
                else:
                    shapes=[mask(a[...,i],64,x,y,cell) for i in range(3)]
            entries.extend(shapely.to_wkb(shapes[i]) for i in indices)
        substrate=shapely.from_wkb(entries[0]).equals(cell)
        if not shapely.from_wkb(entries[-1]).is_empty:
            raise ValueError("The upper optical reference cuts a solid material")
        index=np.r_[0,np.cumsum([len(item) for item in entries],dtype=np.int64)]
        raw=np.frombuffer(b"".join(entries),dtype=np.uint8)
        payload=out/"sections.npz"
        np.savez_compressed(payload,wkb=raw,offsets=index)
        dat={"kind":"retained_contours","source_file":str(source),"source_sha256":field.meta["source_sha256"],
             "materials":field.meta["source_materials"],"roles":field.meta["roles"],"layer_channels":indices,"bounds_xy_um":bounds,
             "zextent_um":list(zextent),"interfaces_um":planes.tolist(),"feature_um":list(feature),
             "reference_step_nm":step_nm,"pitch_nm":field.pitch*1000,
             "sections_sha256":hashlib.sha256(payload.read_bytes()).hexdigest(),
             "file_bytes":payload.stat().st_size,"silicon_substrate_for_rcwa":substrate,
             "section_rules":"linear Z interpolation of native cumulative occupancy, XY contour >0.5"}
        write_json(out/"retained.json",dat)
        return out/"retained.json"
    finally:
        field.h.close()


def section_objects(package):
    package=Path(package)
    m=read_json(package)
    data=package.parent/"sections.npz"
    if hashlib.sha256(data.read_bytes()).hexdigest()!=m["sections_sha256"]:
        raise ValueError("The retained-contour file hash disagrees with the manifest")
    with np.load(data,allow_pickle=False) as f:
        raw=f["wkb"].tobytes()
        offsets=f["offsets"]
    return m, [shapely.from_wkb(raw[a:b]) for a,b in zip(offsets[:-1],offsets[1:])]


def topology(p):
    from sections import polygons
    valid=polygons(p)
    return len(valid),sum(len(q.interiors) for q in valid)


def generate(package, out, shift_nm=0., edge_offset_nm=0., depth_scale=1., tag="retained"):
    from planar import merged

    m, shapes=section_objects(package)
    if not np.isfinite([shift_nm,edge_offset_nm,depth_scale]).all() or depth_scale<=0:
        raise ValueError("Finite edits and a positive depth scale are required")
    if edge_offset_nm and m["roles"] not in (["air","silicon"],["silicon"]):
        raise ValueError("An independent Si edge offset requires bare silicon. Films can be moved with the whole stack")
    bounds=m["bounds_xy_um"]
    cell=box(bounds[0],bounds[2],bounds[1],bounds[3])
    out=Path(out).resolve()
    if (out/"manifest.json").is_file():
        manifest=read_json(out/"manifest.json")
        if manifest["source"].get("edits")!={"shift_nm":shift_nm,"edge_offset_nm":edge_offset_nm,"depth_scale":depth_scale}:
            raise ValueError("Choose a fresh directory for different geometry edits")
        if manifest["source"]["sections_sha256"]!=m["sections_sha256"]:
            raise ValueError("Choose a fresh directory for a different source archive")
        return manifest
    out.mkdir(parents=True,exist_ok=True)
    planes=np.asarray(m["interfaces_um"])
    depth_floor, peak=m["feature_um"]
    if depth_scale!=1.:
        inside=(planes>=depth_floor-1e-10)&(planes<=peak+1e-10)
        planes[inside]=peak+(planes[inside]-peak)*depth_scale
        if np.any(np.diff(planes)<=0):
            raise ValueError("The requested depth takes a slab past the fixed optical reference")
    nested=[{}, {}, {}]
    rows={"silicon":[],"films":[]}
    channels=m.get("layer_channels",[0,1,2])
    per_layer=len(channels)
    lx=bounds[1]-bounds[0]
    for i,(lo,hi) in enumerate(zip(np.r_[m["zextent_um"][0],planes[:-1]],planes)):
        polys=shapes[i*per_layer:(i+1)*per_layer]
        for j,p in zip(channels,polys):
            if p.is_empty or p.equals(cell):
                fixed=p
            else:
                fixed=p
                if edge_offset_nm:
                    fixed=p.buffer(edge_offset_nm/1000,quad_segs=6).intersection(cell)
                    if topology(fixed)!=topology(p) or not fixed.is_valid:
                        raise ValueError(f"The edge offset changes contour topology at slab {i}")
                if shift_nm:
                    dx=(shift_nm/1000)%lx
                    shifted=shapely.union_all([translate(fixed,xoff=a).intersection(cell) for a in (dx,dx-lx)])
                    if abs(shifted.area-fixed.area)>max(1e-10,fixed.area*1e-9):
                        raise ValueError(f"Periodic translation failed to preserve area at slab {i}")
                    fixed=shifted
            group="silicon" if j==0 else "films"
            nested[j]=merged(rows[group],nested[j],j,fixed,float(lo),float(hi))
    source={"kind":"retained_contours","sections_sha256":m["sections_sha256"],
            "edits":{"shift_nm":shift_nm,"edge_offset_nm":edge_offset_nm,"depth_scale":depth_scale}}
    return write_stack(out,rows,bounds,m["zextent_um"],planes,source,tag)


def write_stack(out, rows, bounds, zextent, planes, source, tag):
    from sections import save_mat

    scripts=[]
    count={}
    for name, items in rows.items():
        if not items:
            continue
        folder=out/name
        folder.mkdir(exist_ok=True)
        save_mat(folder,items,bounds,name)
        scripts.append(folder/"import_slices.lsf")
        count[name]={"polygons":len(items),"vertex_count":sum(len(p.exterior.coords)-1 for _,p,_,_ in items),
                     "partition_bytes":(folder/"partition.mat").stat().st_size}
    lsf=out/"import_stack.lsf"
    lsf.write_text("\n".join(f'feval("{p.as_posix()}");' for p in scripts),encoding="utf8")
    manifest={"sub":len(planes),"models":{tag:str(lsf)},"interfaces_um":np.round(planes,12).tolist(),
              "case":{"bounds_um":[*bounds,*zextent],"wavelength_nm":532,
                      "target_orders":[[i,j] for i in (-5,-1,0,1,5) for j in (-1,0,1)]},
              "source":{**source,"groups":count},
              "results":str(out/"runs")}
    write_json(out/"manifest.json",manifest)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    a=sub.add_parser("fit")
    a.add_argument("vdata",type=Path)
    a.add_argument("out",type=Path)
    a.add_argument("--step-nm",type=float,default=10.)
    a=sub.add_parser("generate")
    a.add_argument("retained_model",type=Path)
    a.add_argument("out",type=Path)
    a.add_argument("--shift-nm",type=float,default=0.)
    a.add_argument("--edge-offset-nm",type=float,default=0.)
    a.add_argument("--depth-scale",type=float,default=1.)
    a.add_argument("--solve",action="store_true")
    a.add_argument("--k",type=int,default=217)
    r=p.parse_args()
    if r.action=="fit":
        print(archive(r.vdata,r.out,r.step_nm))
    else:
        m=generate(r.retained_model,r.out,r.shift_nm,r.edge_offset_nm,r.depth_scale)
        if r.solve and not read_json(r.retained_model).get("silicon_substrate_for_rcwa",True):
            p.error("Geometry exported. This RCWA adapter requires a solid silicon substrate")
        print(solve(m,r.k) if r.solve else r.out/"manifest.json")


if __name__=="__main__":
    main()
