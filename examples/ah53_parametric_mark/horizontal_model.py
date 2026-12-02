"""Fit native horizontal profiles, sample individual heights, or export an RCWA geometry."""
import argparse
import hashlib
from pathlib import Path
import tempfile

import numpy as np
from shapely.geometry import mapping

from edge_profiles import EdgeProfiles
from horizontal_walls import edit
from rcwa_backend import read_json, solve, write_json
from retained import choose_planes, write_stack


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(source, out, z_stride=1, max_error_counts=None, count_step=1):
    from silicon import finite_stripe_layout
    from wafer import NativeField

    out=Path(out).resolve()
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Choose a new package directory: {out}")
    field=NativeField(source)
    try:
        roles=field.meta["roles"]
        channels=[0]+([1] if "oxide" in roles else [])+([2] if "nitride" in roles else [])
        planes,extent,feature=choose_planes(field,10.,allow_finite=True)
        try:
            layout=finite_stripe_layout(field)
            reason=None
        except ValueError as problem:
            layout=None
            reason=str(problem)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            folder=Path(tmp)/"profile"
            folder.mkdir()
            members=[]
            for ch in channels:
                name=f"occupancy_{ch}.npz"
                path=EdgeProfiles.fit(field,ch,z_stride,max_error_counts,count_step).save(folder/name)
                members.append(dict(channel=ch,file=name,sha256=digest(path)))
            model=dict(schema="horizontal-profiles-v1",channels=members,
                       source_sha256=field.meta["source_sha256"],materials=field.meta["source_materials"],
                       roles=roles,z_stride=z_stride,max_error_counts=max_error_counts,count_step=count_step,
                       default_planes_um=planes.tolist(),feature_um=list(feature),
                       extent_um=list(extent),layout=layout,editable_layout_issue=reason)
            write_json(folder/"horizontal.json",model)
            folder.rename(out)
    finally:
        field.h.close()
    return out/"horizontal.json"


def open_model(path):
    path=Path(path)
    model=read_json(path)
    if model.get("schema")!="horizontal-profiles-v1":
        raise ValueError("Unsupported horizontal profile package")
    profiles={}
    for member in model["channels"]:
        file=path.parent/member["file"]
        if digest(file)!=member["sha256"]:
            raise ValueError(f"Horizontal profile checksum mismatch: {file}")
        prof=EdgeProfiles.load(file)
        if prof.source_sha256!=model["source_sha256"] or prof.channel!=member["channel"]:
            raise ValueError("Mismatched profile provenance or material channel")
        profiles[prof.channel]=prof
    return model,profiles


def sections(model, profiles, z, *, simplify_nm=0., ler_scale=1., width_delta_nm=0., smooth_nm=200.):
    if not np.isfinite(simplify_nm) or simplify_nm<0:
        raise ValueError("Contour tolerance must be nonnegative and finite")
    shapes={ch:p.section(z) for ch,p in profiles.items()}
    changed=edit(shapes[0],z,profiles[0],model["layout"],ler_scale,width_delta_nm,smooth_nm)
    if changed is not shapes[0] and any(not p.equals(profiles[0].cell) for ch,p in shapes.items() if ch):
        raise ValueError(f"At Z={z*1000:g} nm a film follows the patterned region. Independent Si wall edits require complete coverage by planar fill in the edited layer")
    shapes[0]=changed
    if simplify_nm:
        shapes={ch:p.simplify(simplify_nm/1000,preserve_topology=True) for ch,p in shapes.items()}
    previous=None
    for shape in shapes.values():
        if not shape.is_valid:
            raise ValueError(f"Invalid simplified contour at Z={z*1000:g} nm")
        if previous is not None and not shape.covers(previous) and previous.difference(shape).area>1e-12:
            raise ValueError(f"Simplification breaks material nesting at Z={z*1000:g} nm, reduce the tolerance")
        previous=shape
    return shapes


def generate(model_path, out, step_nm=None, **options):
    from planar import merged

    model,profiles=open_model(model_path)
    out=Path(out).resolve()
    planes=np.array(model["default_planes_um"])
    if step_nm is not None:
        if not np.isfinite(step_nm) or step_nm<=0:
            raise ValueError("Slab thickness must be finite and positive")
        lo,hi=model["feature_um"]
        interior=np.arange(lo,hi,step_nm/1000)
        planes=np.round(np.r_[planes[0],interior[interior<hi-1e-10],hi,planes[-1]],12)
    if np.any(np.diff(planes)<=0):
        raise ValueError("RCWA interfaces must be increasing")
    signature=dict(kind="horizontal_profiles",model_sha256=digest(Path(model_path)),step_nm=step_nm,edits=options)
    if out.exists() and any(out.iterdir()):
        saved=out/"manifest.json"
        if not saved.is_file():
            raise FileExistsError(f"Choose an empty output directory: {out}")
        manifest=read_json(saved)
        if any(manifest["source"].get(k)!=v for k,v in signature.items()):
            raise FileExistsError(f"Choose a new directory for a different geometry: {out}")
        needed=[Path(next(iter(manifest["models"].values())))]
        for group in manifest["source"]["groups"]:
            needed.extend(out/group/name for name in ("partition.mat","import_slices.lsf"))
        if not all(p.is_file() for p in needed):
            raise FileNotFoundError(f"Incomplete geometry in {out}")
        return manifest
    out.mkdir(parents=True,exist_ok=True)
    extent=model["extent_um"]
    groups={"silicon":[],"films":[]}
    previous={ch:{} for ch in profiles}
    for i,(lo,hi) in enumerate(zip(np.r_[extent[0],planes[:-1]],planes)):
        slab=sections(model,profiles,(lo+hi)/2,**options)
        if i==0:
            signature["silicon_lower_halfspace"]=slab[0].equals(profiles[0].cell)
        if i==len(planes)-1 and any(not p.is_empty for p in slab.values()):
            raise ValueError("Top reference lies inside the sample")
        for ch,p in slab.items():
            rows=groups["silicon" if ch==0 else "films"]
            previous[ch]=merged(rows,previous[ch],ch,p,float(lo),float(hi))
    return write_stack(out,groups,profiles[0].bounds.tolist(),extent,planes,signature,"horizontal")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    commands=cli.add_subparsers(dest="action",required=True)
    a=commands.add_parser("fit")
    a.add_argument("source",type=Path)
    a.add_argument("out",type=Path)
    a.add_argument("--z-stride",type=int,default=1,help="1 retains every native voxel centre")
    a.add_argument("--max-error-counts",type=int,help="Adaptive shared Z anchors by cumulative occupancy error (0 to 128)")
    a.add_argument("--count-step",type=int,choices=(1,2,4,8,16,32,64),default=1,
                   help="Quantize occupancy counts on the full native Z grid (1 preserves the source)")
    for name in ("slice","generate"):
        p=commands.add_parser(name)
        p.add_argument("model",type=Path)
        p.add_argument("out",type=Path)
        p.add_argument("--simplify-nm",type=float,default=0.)
        p.add_argument("--ler-scale",type=float,default=1.)
        p.add_argument("--width-delta-nm",type=float,default=0.)
        p.add_argument("--smooth-nm",type=float,default=200.,help="Gaussian sigma along each sidewall edge")
        if name=="slice":
            p.add_argument("--z-nm",type=float,required=True)
        else:
            p.add_argument("--step-nm",type=float,help="RCWA slab spacing in the active vertical interval")
            p.add_argument("--solve",action="store_true")
            p.add_argument("--k",type=int,default=217)
    args=cli.parse_args()
    if args.action=="fit":
        print(fit(args.source,args.out,args.z_stride,args.max_error_counts,args.count_step))
        return
    options={name:getattr(args,name) for name in ("simplify_nm","ler_scale","width_delta_nm","smooth_nm")}
    if args.action=="generate":
        manifest=generate(args.model,args.out,args.step_nm,**options)
        if args.solve and not manifest["source"]["silicon_lower_halfspace"]:
            cli.error("This solver configuration requires silicon at the lower reference plane")
        print(solve(manifest,args.k) if args.solve else args.out/"manifest.json")
    else:
        if args.out.exists():
            cli.error("Choose a new slice output file")
        model,profiles=open_model(args.model)
        geometries=sections(model,profiles,args.z_nm/1000,**options)
        features=[dict(type="Feature",properties=dict(cumulative_channel=ch,z_nm=args.z_nm,coordinate_unit="um"),
                       geometry=mapping(p)) for ch,p in geometries.items()]
        write_json(args.out,dict(type="FeatureCollection",features=features))
        print(args.out)


if __name__=="__main__":
    main()
