"""Measure the tradeoff of topology-preserving XY contour simplification."""
from pathlib import Path
import sys
import numpy as np
import shapely
from shapely import STRtree
from benchmark import HERE, lines, compare,write_rows
from edge_profiles import EdgeProfiles


def segments(g):
    return np.concatenate([np.stack([np.asarray(p.coords)[:-1],np.asarray(p.coords)[1:]],axis=1) for p in lines(g)])


def distance_to_segment(q,seg):
    vector=seg[:,1]-seg[:,0]
    scale=np.einsum("ij,ij->i",q-seg[:,0],vector)/np.maximum(np.einsum("ij,ij->i",vector,vector),1e-40)
    return np.linalg.norm(q-(seg[:,0]+np.clip(scale,0,1)[:,None]*vector),axis=1)


def directed_bound(a,b,tol_nm=.005):
    """Bound continuous line Hausdorff distance to tol_nm by subdividing uncertain segments.

    For each source segment, distance to the particular target segment closest
    to its midpoint is convex along the source segment. Its maximum endpoint
    distance is therefore an upper bound for distance to the entire target.
    Distances at the midpoint and all original vertices provide lower bounds.
    """
    src=segments(a)
    tgt=segments(b)
    tree=STRtree(shapely.linestrings(tgt))
    def nearest(pts):
        ix=tree.nearest(shapely.points(pts))
        return tgt[ix],distance_to_segment(pts,tgt[ix])
    _,d0=nearest(src.reshape(-1,2))
    best=float(d0.max())
    allowed=tol_nm/1000
    for it in range(55):
        mid=src.mean(axis=1)
        near,dist=nearest(mid)
        best=max(best,float(dist.max()))
        upper=np.maximum(distance_to_segment(src[:,0],near),distance_to_segment(src[:,1],near))
        active=upper>best+allowed
        if not active.any():
            return 1000*best,1000*(best+allowed)
        sub=src[active]
        pts=mid[active]
        src=np.concatenate([np.stack([sub[:,0],pts],axis=1),np.stack([pts,sub[:,1]],axis=1)])
    raise RuntimeError("Distance bound did not converge")


def nvertices(shape):
    from sections import polygons
    return sum(len(r.coords)-1 for p in polygons(shape) for r in [p.exterior,*p.interiors])


def main():
    rows=[]
    for case,heights in (("rough20",[227,240,250,350,490]),("low25_10",[235,350,490])):
        model=EdgeProfiles.load(HERE/"packages"/case/"full.npz")
        inner=model.cell.buffer(-.24*model.pitch)
        for z in heights:
            native=model.section(z/1000)
            a=native.boundary.intersection(inner)
            ref=None
            for tol in (.1,.5,2.,5.):
                simplified=native.simplify(tol/1000,preserve_topology=True)
                b=simplified.boundary.intersection(inner)
                vals,ref=compare(native,simplified,a,b,ref)
                lower=max(directed_bound(a,b)[0],directed_bound(b,a)[0])
                upper=lower+.005
                nv=nvertices(native)
                sv=nvertices(simplified)
                rows.append(dict(case=case,z_nm=z,tolerance_nm=tol,native_vertices=nv,
                                 simplified_vertices=sv,reduction_pct=100*(1-sv/nv),
                                 hausdorff_lower_nm=lower,hausdorff_upper_nm=upper,**vals))
            write_rows(HERE/"simplification.csv",rows)
            print(case,z,flush=True)
if __name__=="__main__":
    main()
