"""Edit the lateral position of measured silicon walls on each horizontal section."""

import numpy as np
import shapely
from scipy.ndimage import distance_transform_edt, gaussian_filter1d


def stripe_edges(section, y, center):
    """Find the interval of silicon containing center on each half-open scanline."""
    rings = [r for p in shapely.get_parts(section) if p.geom_type == "Polygon"
             for r in (p.exterior, *p.interiors)]
    left = np.full(len(y), -np.inf)
    right = np.full(len(y), np.inf)
    parity = np.zeros(len(y), dtype=int)
    for ring in rings:
        xy = np.asarray(ring.coords)
        a,b = xy[:-1],xy[1:]
        lo = y.searchsorted(np.minimum(a[:,1],b[:,1]))
        hi = y.searchsorted(np.maximum(a[:,1],b[:,1]))
        n = hi-lo
        i = np.repeat(np.arange(n.size),n)
        row = np.arange(len(i)) + np.repeat(lo-(np.cumsum(n)-n),n)
        x = a[i,0] + (b[i,0]-a[i,0])*(y[row]-a[i,1])/(b[i,1]-a[i,1])
        lower = x <= center
        np.add.at(parity,row[lower],1)
        np.maximum.at(left,row[lower],x[lower])
        np.minimum.at(right,row[~lower],x[~lower])
    return left,right,(parity%2==1)


def ramp(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)


def edit(section, z, profile, layout, ler_scale=1., width_delta_nm=0., smooth_nm=200.):
    """Band-limited LER gain and local CD edit in the resolved wall interior.

    Measure each actual wall x(y) including bends at this height. Use a Gaussian
    mean along y to separate long and short scales. Piecewise-linear displacements
    vanish at stripe centre lines and between neighbouring stripes. Both end caps,
    floor and top are protected by finite fade bands. All lengths are in µm
    unless labelled otherwise.
    """
    if not np.isfinite([ler_scale,width_delta_nm,smooth_nm]).all() or ler_scale<0 or smooth_nm<=0:
        raise ValueError("Expected finite wall edits, nonnegative LER gain and positive smoothing width")
    if ler_scale==1. and width_delta_nm==0.:
        return section
    if not layout:
        raise ValueError("Wall editing requires resolved, separate stripes aligned along Y")
    centers=np.asarray(layout["bar_centers_x_um"])
    x0,x1=profile.bounds[:2]
    cuts=np.r_[x0,(centers[:-1]+centers[1:])/2,x1]
    floor=layout["_resolved_from_um"]
    top=layout["top_nm"]/1000
    pitch=profile.pitch
    fade_z=max(pitch,.07*(top-floor))
    weight_z=ramp((z-floor)/fade_z)*ramp((top-pitch/2-z)/fade_z)
    if not weight_z or section.is_empty or section.equals(profile.cell):
        return section
    yy=profile.y[1:-1]
    sigma_um=smooth_nm/1000
    transforms=[]
    for i,c in enumerate(centers):
        l,r,inside=stripe_edges(section,yy,c)
        valid=inside & (l>cuts[i]+pitch/2) & (r<cuts[i+1]-pitch/2) & (r-l>2*pitch)
        if not valid.any():
            continue
        end0,end1=layout["_layout_audit"]["stripe_y_bounds_um"][i]
        guard=min(1.,.08*(end1-end0))
        fade=min(.4,guard)
        w=ramp((np.minimum(yy-end0,end1-yy)-guard)/fade)*weight_z
        w*=ramp((distance_transform_edt(valid)*pitch-pitch)/min(.25,guard))
        if not w.any():
            continue
        for raw,a,b,side in ((l,cuts[i],c,-1.),(r,c,cuts[i+1],1.)):
            edge=np.interp(yy,yy[valid],raw[valid])
            mean=gaussian_filter1d(edge,sigma_um/pitch,mode="nearest")
            dx=w*((ler_scale-1.)*(edge-mean) + side*width_delta_nm/2000.)
            if np.any((dx!=0.) & ((edge+dx<=a)|(edge+dx>=b))):
                raise ValueError(f"Wall edit would fold stripe {i+1} at Z={1000*z:g} nm")
            transforms.append((a,b,edge,dx))
    if not transforms:
        return section

    def move(xy):
        x,y=xy.T
        out=xy.copy()
        for a,b,edge,shift in transforms:
            hit=(x>a)&(x<b)
            if not np.any(hit):
                continue
            ry=y[hit]
            pos=np.interp(ry,yy,edge)
            hat=np.minimum((x[hit]-a)/(pos-a),(b-x[hit])/(b-pos))
            out[hit,0]+=np.clip(hat,0.,1.)*np.interp(ry,yy,shift,left=0.,right=0.)
        return out
    fine=shapely.segmentize(section,pitch/2)
    changed=shapely.transform(fine,move).simplify(0.,preserve_topology=True)
    if not changed.is_valid or not profile.cell.covers(changed):
        raise ValueError(f"Wall edit did not preserve valid in-cell polygons at Z={1000*z:g} nm")
    return changed
