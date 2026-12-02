"""Compare a parametric strip mark to a native VDATA on the original physical grid."""

import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent / "AH53_RCWA_Multifilm_Convergence/z"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
from wafer import NativeField
from sections import mask


def section_fraction(section, x, y, pitch):
    """Compute exact area fractions for an XY Shapely section on rectangular pixels."""
    size = (len(y), len(x))
    if section.is_empty:
        return np.zeros(size, dtype=np.float32)
    x0, y0, x1, y1 = section.bounds
    if section.geom_type == "Polygon" and section.equals(shapely.box(x0, y0, x1, y1)):
        fx = np.clip(np.minimum(x + pitch / 2, x1) - np.maximum(x - pitch / 2, x0), 0, pitch) / pitch
        fy = np.clip(np.minimum(y + pitch / 2, y1) - np.maximum(y - pitch / 2, y0), 0, pitch) / pitch
        return np.outer(fy, fx).astype(np.float32)

    # Prepared center classification is exact for cells untouched by a polygon edge.
    shapely.prepare(section)
    values = shapely.contains_xy(section, x[None, :], y[:, None]).astype(np.float32)
    segments = shapely.segmentize(shapely.get_parts(section.boundary), pitch * .8)
    edges, ring = shapely.get_coordinates(segments, return_index=True)
    # A sub-pixel edge segment can touch only the cells in its endpoint box.
    indices = np.floor((edges - [x[0] - pitch / 2, y[0] - pitch / 2]) / pitch).astype(int)
    valid_segments = ring[1:] == ring[:-1]
    first, last = indices[:-1][valid_segments], indices[1:][valid_segments]
    lower, upper = np.minimum(first,last), np.maximum(first,last)
    offsets = np.array([(0,0),(1,0),(0,1),(1,1)])
    candidates = lower[:,None] + offsets
    candidates = candidates[np.all(candidates <= upper[:,None],axis=2)]
    candidate_x, candidate_y = candidates.T
    valid = ((0 <= candidate_x) & (candidate_x < len(x)) & (0 <= candidate_y) & (candidate_y < len(y)))
    ids = np.unique(candidate_y[valid]*len(x) + candidate_x[valid])
    iy, ix = np.divmod(ids, len(x))
    # Intersect local bands so only nearby polygon segments are involved in each pixel.
    by_band = np.split(np.arange(len(iy)), np.flatnonzero(np.diff(iy // 16)) + 1)
    for band in by_band:
        if not len(band):
            continue
        yy, xx = y[iy[band]], x[ix[band]]
        ymin, ymax = yy[0] - pitch / 2, yy[-1] + pitch / 2
        local = shapely.clip_by_rect(section, x[0]-pitch, ymin-pitch/4, x[-1]+pitch, ymax+pitch/4)
        if not local.is_valid:
            local = shapely.make_valid(local)
        cells = shapely.box(xx-pitch/2, yy-pitch/2, xx+pitch/2, yy+pitch/2)
        area = shapely.area(shapely.intersection(local, cells)) / pitch**2
        values[iy[band], ix[band]] = np.clip(area, 0, 1)
    return values


def silicon_fraction(model, x, y, lo, hi, pitch, detail):
    flat = [getattr(model, key, None) for key in ("bottom_um", "top_um")]
    edges = [lo, *sorted({v for v in flat if v is not None and lo < v < hi}), hi]
    nodes, weights = ([-np.sqrt(.6), 0., np.sqrt(.6)], [5/18, 4/9, 5/18]) if detail else ([0.], [1.])
    result = np.zeros((len(y), len(x)), dtype=np.float32)
    for bottom, top in zip(edges, edges[1:]):
        for node, weight in zip(nodes, weights):
            z = (bottom+top + node*(top-bottom))/2
            result += section_fraction(model.section(z), x, y, pitch) * (weight*(top-bottom)/(hi-lo))
    return np.clip(result, 0, 1)


def film_area_samples(film, x, y, pitch, detailed):
    if film is None:
        return []
    offsets, weights = ([-1/np.sqrt(3), 1/np.sqrt(3)], [.5, .5]) if detailed else ([0.], [1.])
    fields = []
    for dx, wx in zip(offsets, weights):
        for dy, wy in zip(offsets, weights):
            oxide, air = film.heights(x[None, :] + dx*pitch/2, y[:, None] + dy*pitch/2)
            oxide, air = (np.broadcast_to(v, (len(y),len(x))).astype(np.float32) for v in (oxide,air))
            if np.any(air < oxide) or (getattr(film,"layer_count",2)==2 and np.any(air <= oxide)):
                raise ValueError("The parametric nitride film crosses its oxide base")
            fields.append((wx*wy, oxide, air))
    return fields


def cumulative_at_z(si, films, lo, hi):
    if not films:
        return np.stack([si, si, si], axis=0)
    ox = np.zeros_like(si)
    air = np.zeros_like(si)
    for weight, oxide_top, air_top in films:
        ox += np.clip((oxide_top-lo)/(hi-lo), 0, 1)*weight
        air += np.clip((air_top-lo)/(hi-lo), 0, 1)*weight
    return np.stack([si, np.maximum(ox, si), np.maximum(air, si)], axis=0)


def material_fractions(cumulative):
    si, oxide, air = cumulative
    return np.stack([si, oxide-si, air-oxide, 1-air], axis=0)


def stats(values):
    vector = np.asarray(values, dtype=float)
    vector = vector[np.isfinite(vector)]
    if not len(vector):
        return dict(count=0, bias=None, rms=None, p95_abs=None, max_abs=None)
    return dict(count=len(vector), bias=float(np.mean(vector)), rms=float(np.sqrt(np.mean(vector**2))),
                p95_abs=float(np.percentile(abs(vector), 95)), max_abs=float(np.max(abs(vector))))


class FractionMetrics:
    def __init__(self):
        self.n = 0
        self.sums = np.zeros((5, 4), dtype="float64")

    def update(self, native, model):
        if not native.size:
            return
        self.n += native.shape[1]
        d = model-native
        self.sums += np.stack([native.sum(1, dtype="float64"), model.sum(1, dtype="float64"),
                               abs(d).sum(1, dtype="float64"), np.square(d).sum(1, dtype="float64"),
                               np.count_nonzero((native>.5)!=(model>.5), axis=1)])

    def add_full_silicon(self,count):
        self.n += count
        self.sums[:2,0] += count

    def result(self, pitch):
        if not self.n:
            return dict(cells=0, materials={})
        output = {}
        for j, name in enumerate(("Si", "SiO2", "Si3N4", "air")):
            n, p, ab, sq, discordant = self.sums[:, j]
            output[name] = dict(native_volume_um3=n*pitch**3, parametric_volume_um3=p*pitch**3,
                                signed_volume_error_um3=(p-n)*pitch**3, integrated_absolute_error_um3=ab*pitch**3,
                                mae_fraction=ab/self.n, rmse_fraction=np.sqrt(sq/self.n),
                                majority_disagreement_cells=int(discordant))
        return dict(cells=self.n, materials=output)


def intervals(model):
    p = model.params
    pitch = float(p["pitch_nm"])*.001
    centers = getattr(model,"centers",None)
    if centers is None:
        centers = float(p["center_x_um"]) + pitch*(np.arange(int(p["bar_count"]))-(int(p["bar_count"])-1)/2)
    centers = np.asarray(centers,dtype=float)
    y_center = float(p["center_y_um"])
    half = float(p["length_nm"])*.0005
    width = float(p.get("line_width_nm", p.get("width_nm", 1600.)))*.001
    return centers, y_center-half, y_center+half, width, pitch


def trace_model(polygon, ys, centers, span, xlo, xhi):
    coords = np.empty((len(ys),2,2), dtype=float)
    coords[:,:,0] = [xlo,xhi]
    coords[:,:,1] = ys[:,None]
    intersections = shapely.intersection(shapely.linestrings(coords), polygon)
    out = np.full((len(centers), 2, len(ys)), np.nan)
    for j, cross in enumerate(intersections):
        bounds = [piece.bounds[::2] for piece in shapely.get_parts(cross)
                  if piece.geom_type == "LineString" and not piece.is_empty]
        for i, xc in enumerate(centers):
            match = [v for v in bounds if xc-span/2 < (v[0]+v[1])/2 < xc+span/2]
            if len(match) == 1 and xlo < match[0][0] < match[0][1] < xhi:
                out[i,:,j] = match[0]
    return out


def trace_native(f, xs, centers, span):
    out = np.full((len(centers), 2, len(f)), np.nan)
    for j, xc in enumerate(centers):
        keep = abs(xs-xc) < span/2
        v = f[:,keep]
        grid = xs[keep]
        above = v > 64
        left = np.argmax(above, axis=1)
        right = above.shape[1]-1 - np.argmax(above[:,::-1], axis=1)
        valid = (left > 0) & (right < len(grid)-1) & (above.sum(axis=1) == right-left+1)
        rows = np.flatnonzero(valid)
        a,b = left[rows],right[rows]
        for side, (u,w) in enumerate(((a-1,a),(b,b+1))):
            out[j,side,rows] = grid[u]+(grid[w]-grid[u])*(64-v[rows,u])/(v[rows,w]-v[rows,u])
    return out


def trace_metrology(ys, native, model, z_nm):
    rows, traces = [], []
    for i in range(native.shape[0]):
        for s in (0,1):
            source, found = native[i,s], model[i,s]
            valid = np.isfinite(source) & np.isfinite(found)
            x = ys[valid]
            a,b = [line[valid] for line in (source, found)]
            residuals = [(q-np.polyval(np.polyfit(x,q,1),x))*1000 if len(x)>=2 else np.full(len(x),np.nan) for q in (a,b)]
            rows.append(dict(z_nm=z_nm, bar=i+1, side="LR"[s], paired_rows=int(valid.sum()),
                             native_missing_rows=int(np.count_nonzero(~np.isfinite(source))),
                             parametric_missing_rows=int(np.count_nonzero(~np.isfinite(found))),
                             native_LER_rms_nm=float(np.nanstd(residuals[0])) if len(x)>=2 else None,
                             parametric_LER_rms_nm=float(np.nanstd(residuals[1])) if len(x)>=2 else None,
                             edge_error_nm=stats((b-a)*1000)))
            for y, orig, tuned, r0, r1 in zip(x,a,b,*residuals):
                traces.append((z_nm,i+1,"LR"[s],float(y),float(orig),float(tuned),float(r0),float(r1)))
        native_cd, fitted_cd = (np.diff(k[i],axis=0)*1000 for k in (native,model))
        rows.append(dict(z_nm=z_nm, bar=i+1, side="CD", native_width_nm=stats(native_cd),
                         parametric_width_nm=stats(fitted_cd), width_error_nm=stats(fitted_cd-native_cd)))
    return rows, traces


def distance_trace(a, b):
    if a.is_empty or b.is_empty:
        return dict(distance_nm=stats([]), sampled_length_um=float(a.length), comparison_length_um=float(b.length))
    pieces = [p for p in shapely.get_parts(a) if p.geom_type in ("LineString","LinearRing") and p.length]
    points = [shapely.line_interpolate_point(p, np.linspace(0., p.length, 1+int(np.ceil(p.length/.02)))) for p in pieces]
    distances = np.concatenate([shapely.distance(v,b) for v in points])*1000 if points else []
    result = dict(distance_nm=stats(distances), sampled_length_um=float(a.length), comparison_length_um=float(b.length))
    if len(distances):
        witnesses=shapely.get_coordinates(shapely.shortest_line(np.concatenate(points)[np.argmax(distances)],b))
        result["maximum_distance_segment_xy_um"] = witnesses.tolist()
    return result


def compare_sections(field, model, x, y, pitch, detailed, out, holdout_y_um):
    centers, low, high, width, span = intervals(model)
    ztop = float(model.params["top_nm"])*.001
    depth = float(model.params["depth_nm"])*.001
    heights = [ztop-depth+depth/2, ztop-depth/6, ztop-.010]
    slice_heights = [ztop-depth+min(.04,depth*.18), *heights]
    yzone = (low+1 <= y) & (y <= high-1)
    if yzone.sum()<2:
        yzone = (low <= y) & (y <= high)
    if not yzone.any():
        raise ValueError("No source Y grid center lies inside the modeled stripe length")
    x_axis = np.r_[x[0]-pitch/2,x,x[-1]+pitch/2]
    y_axis = np.r_[y[0]-pitch/2,y,y[-1]+pitch/2]
    cell = shapely.box(x_axis[0],y_axis[0],x_axis[-1],y_axis[-1])
    inner = cell.buffer(-pitch*.24)
    edges, traces, distances, end_metrics = [], [], [], []
    edge_holdout = []
    held = np.zeros(y[yzone].shape,dtype=bool)
    for lo,hi in holdout_y_um:
        held |= (lo <= y[yzone]) & (y[yzone] < hi)
    overlays, slices = [], []
    for z_um in slice_heights:
        f = field.sample(z_um)[...,0]
        native = mask(f,64,x_axis,y_axis,cell)
        shape = model.section(z_um)
        a = native.boundary.intersection(inner)
        b = shape.boundary.intersection(inner)
        slices.append((z_um,a,b))
        distances.append(dict(z_nm=z_um*1000, native_to_parametric=distance_trace(a,b),
                              parametric_to_native=distance_trace(b,a),
                              area_symmetric_difference_um2=float(native.symmetric_difference(shape.intersection(cell)).area)))
        if z_um in heights:
            true = trace_native(f[yzone,:],x,centers,span)
            pred = trace_model(shape,y[yzone],centers,span,x_axis[0],x_axis[-1])
            metrics, trace = trace_metrology(y[yzone],true,pred,z_um*1000)
            edges.extend(metrics)
            traces.extend(trace)
            if held.any():
                errors = (pred[...,held] - true[...,held])*1000
                edge_holdout.extend(dict(z_nm=z_um*1000,bar=bar+1,side="LR"[side],edge_error_nm=stats(errors[bar,side]))
                                    for bar in range(len(centers)) for side in (0,1))
            # At each bar center, intersect in Y; each retained part should close inside the wafer.
            for bar, center in enumerate(centers,1):
                ln = LineString([(center,y_axis[0]),(center,y_axis[-1])])
                endpoints = []
                for piece in (native,shape):
                    legs = [p for p in shapely.get_parts(piece.intersection(ln))
                            if p.geom_type=="LineString" and not p.is_empty]
                    leg = [p.bounds[1::2] for p in legs if p.bounds[1]<(low+high)/2<p.bounds[3]]
                    endpoints.append(leg[0] if len(leg)==1 else (None,None))
                original, generated = endpoints
                errors = [(post-pre)*1000 if None not in (pre,post) else None
                          for pre,post in zip(original,generated)]
                end_metrics.append(dict(z_nm=z_um*1000, bar=bar, original_y_um=original,
                                        parametric_y_um=generated, end_error_nm=errors))
        if detailed and z_um in (slice_heights[0],slice_heights[-1]):
            overlays.append((z_um, a, b))
    if detailed:
        with (out / "edge_traces.csv").open("w",encoding="utf-8-sig",newline="") as handle:
            w = csv.writer(handle)
            w.writerow(["z_nm","bar","side","y_um","native_x_um","parametric_x_um","native_detrended_nm","parametric_detrended_nm"])
            w.writerows(traces)
    directions = ("native_to_parametric","parametric_to_native")
    worst = max(((entry[d]["distance_nm"]["max_abs"] or -1,i,d) for i,entry in enumerate(distances) for d in directions))
    local_view = None if worst[0]<0 else (slices[worst[1]], worst[0], distances[worst[1]][worst[2]]["maximum_distance_segment_xy_um"])
    return dict(contour_distance=distances, edge_CD_LER=edges, edge_positions_heldout_y=edge_holdout, end_locations=end_metrics,
                edge_y_window_um=[float(y[yzone][0]),float(y[yzone][-1])]), overlays, traces, local_view


def region_selection(model, x, y, holdout):
    centers, ymin, ymax, width, pitch = intervals(model)
    x_dist = np.min(abs(x[:,None]-centers),axis=1)
    y_inside = (y >= ymin+1) & (y <= ymax-1)
    y_end = (abs(y-ymin)<=.6)|(abs(y-ymax)<=.6)
    held = np.zeros(y.shape,dtype=bool)
    for lo,hi in holdout:
        held |= (lo <= y)&(y < hi)
    x_mark = (x>=centers[0]-width/2-1) & (x<=centers[-1]+width/2+1)
    mark = ((y>=ymin-1)&(y<=ymax+1))[:,None] & x_mark[None,:]
    wall = y_inside[:,None] & (abs(x_dist-width/2)<.28)[None,:]
    trench = y_inside[:,None] & (x_dist>width/2+.12)[None,:] & x_mark[None,:]
    return dict(mark=mark,sidewall=wall,trench_bottom=trench,endcaps=y_end[:,None]&x_mark[None,:],
                heldout_y=held[:,None]&mark, top_corners=wall)


def plots(out, position, overlays, traces, xs, ys, native_fields, model_fields, trench, local_view):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.font_manager import fontManager
    from matplotlib.patches import Patch

    cn_font = Path("C:/Windows/Fonts/msyh.ttc")
    if cn_font.exists():
        fontManager.addfont(cn_font)
        plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(2,3,figsize=(13.1,7.4),layout="constrained")
    colors = ("#42698b","#c47245")
    native_color,gen_color = colors

    for (level,a,b), dst in zip(overlays,ax[0,:2]):
        for geom,color,label,ls in ((a,native_color,"体素基准","-"),(b,gen_color,"参数几何","--")):
            for n,p in enumerate(shapely.get_parts(geom)):
                if p.geom_type in ("LineString","LinearRing"):
                    vx,vy = np.asarray(p.coords).T
                    dst.plot(vx,vy,label=label if n==0 else None,color=color,lw=1.1,ls=ls)
        dst.set(title=f"水平截面 Z={level*1000:.1f} nm",xlabel="X（µm）",ylabel="Y（µm）")
        handles,labels = dst.get_legend_handles_labels()
        if handles:
            dst.legend(loc="lower right",frameon=False,fontsize=8)

    if traces:
        data = np.array([(float(z),float(bar),1. if side=="R" else 0.,y,pr0,pr1) for z,bar,side,y,_,_,pr0,pr1 in traces])
        top = np.max(data[:,0])
        chosen = data[(data[:,0]==top)&(data[:,1]==np.median(data[:,1]))&(data[:,2]==1)]
        if not len(chosen):
            chosen = data[data[:,0]==top]
        dst=ax[0,2]
        for k,(c,caption) in enumerate(zip(colors,("体素基准","参数几何"))):
            dst.plot(chosen[:,3],chosen[:,4+k],color=c,label=caption,linewidth=1.05)
        dst.set(title=f"长边的去趋势横向起伏，Z={top:.1f} nm",xlabel="Y（µm）",ylabel="边缘偏移（nm）")
        dst.legend(frameon=False,fontsize=8)
    else:
        ax[0,2].axis("off")

    materials = (("硅","#44607a"),("氧化硅","#8dbfaf"),("氮化硅","#e0a455"),("空气","#f6f5f1"))
    label_colors = ListedColormap([color for _,color in materials])
    for dst,field,label in zip(ax[1,:2],(native_fields,model_fields),("体素","参数模型")):
        dst.pcolormesh(xs,position["z_nm"],np.argmax(field,axis=0),cmap=label_colors,vmin=-.5,vmax=3.5,shading="nearest")
        dst.set(title=f"{label} XZ 多材料截面",xlabel="X（µm）",ylabel="Z（nm）",
                ylim=(max(position["z_nm"][0],position["low_nm"]-40),min(position["z_nm"][-1],position["top_nm"]+90)))
    ax[1,0].legend(handles=[Patch(facecolor=color,edgecolor="#75808a",linewidth=.4,label=label) for label,color in materials],
                   loc="upper center",ncols=4,frameon=False,fontsize=8)
    dst=ax[1,2]
    for i,(field,label,color) in enumerate(zip(trench,("体素基准","参数几何"),colors)):
        dst.plot(xs,field,label=label,color=color,lw=1.2,ls="-" if i==0 else "--")
    dst.set(title="同一 XZ 截面的硅等效高度",xlabel="X（µm）",ylabel="Z（nm）")
    dst.legend(frameon=False,fontsize=8)
    fig.savefig(out/"geometry_comparison.png",dpi=155)
    plt.close(fig)
    if local_view is not None:
        (level,a,b),error,segment=local_view
        midpoint=np.mean(segment,axis=0)
        radius=max(.10,error*.001*1.5)
        window=shapely.box(*(np.r_[midpoint-radius,midpoint+radius]))
        fig,axis=plt.subplots(figsize=(6.8,6),layout="constrained")
        for geom,color,label,ls in ((a,native_color,"体素基准","-"),(b,gen_color,"参数几何","--")):
            for n,p in enumerate(shapely.get_parts(geom.intersection(window))):
                if p.geom_type in ("LineString","LinearRing"):
                    axis.plot(*np.asarray(p.coords).T,label=label if n==0 else None,color=color,lw=1.5,ls=ls)
        axis.plot(*np.asarray(segment).T,"o-",color="#33674f",lw=1.0,ms=4,label=f"采样最大距离 {error:.2f} nm")
        axis.set(title=f"四个高度截面中的最大采样边界差，Z={level*1000:.2f} nm",
                 xlabel="X（µm）",ylabel="Y（µm）",xlim=window.bounds[::2],ylim=window.bounds[1::2],aspect="equal")
        axis.legend(frameon=False,fontsize=8)
        fig.savefig(out/"geometry_detail.png",dpi=150)
        plt.close(fig)


def validate_geometry(source, silicon, film, out, *, detailed=True, holdout_y_um=()):
    """Audit fitted geometry and its per-material overlap with the original fill fractions."""
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    holdout_y_um = tuple(holdout_y_um)
    native=NativeField(Path(source))
    started=time.perf_counter()
    try:
        pitch=float(native.pitch)
        x,y,z = [origin+(np.arange(n)+.5)*pitch for origin,n in zip(native.origin,native.shape)]
        xb,yb,zb = [origin+np.arange(n+1)*pitch for origin,n in zip(native.origin,native.shape)]
        top=float(silicon.params["top_nm"])*.001
        bottom=top-float(silicon.params["depth_nm"])*.001
        center=float(silicon.params["center_y_um"])
        source_cell=shapely.box(xb[0],yb[0],xb[-1],yb[-1])
        bulk=getattr(silicon,"cell",None)
        covers_source=bulk is not None and bulk.buffer(1e-12).covers(source_cell)
        if film is not None:
            film.validate(silicon_top_um=top)
        films=film_area_samples(film,x,y,pitch,detailed)
        regions=region_selection(silicon,x,y,holdout_y_um)
        region_counts={name:int(np.count_nonzero(m)) for name,m in regions.items()}
        moments={k:FractionMetrics() for k in ("wafer","interface_cells",*regions)}
        film_height_native=[np.zeros((len(y),len(x)),dtype=np.float32) for _ in range(2)]
        si_column_native=np.zeros_like(film_height_native[0])
        si_column_param=np.zeros_like(si_column_native)
        rising_columns=np.zeros((2,len(y),len(x)),dtype=bool)
        rising_count=np.zeros(2,dtype=np.int64)
        last_member=None
        probes=[]
        yidx=int(np.argmin(abs(y-center)))
        slice_original=np.empty((4,len(z),len(x)),dtype=np.float32)
        slice_parametric=np.empty_like(slice_original)
        for zi,(lo,hi) in enumerate(zip(zb[:-1],zb[1:])):
            raw=native.ds[zi]
            if zi%10==0:
                print("geometry validation",out.name,"slice",zi,"/",len(z),flush=True)
            active_regions = [name for name in regions if bottom-.05 <= z[zi] <= top+.1
                              and (name!="trench_bottom" or z[zi]<=bottom+.087)
                              and (name!="top_corners" or z[zi]>=top-.045)]
            below_floor = (covers_source and hi <= getattr(silicon,"floor_min",-np.inf)
                           and lo >= silicon.bottom_um-1e-12)
            # No boundary quadrature or full-material temporary is needed in a witness-verified solid slab.
            if below_floor and np.min(raw[...,0])==128:
                moments["wafer"].add_full_silicon(len(y)*len(x))
                for name in active_regions:
                    moments[name].add_full_silicon(region_counts[name])
                for integ in (*film_height_native,si_column_native,si_column_param):
                    integ+=1
                slice_original[:,zi,:]=[[1.],[0.],[0.],[0.]]
                slice_parametric[:,zi,:]=slice_original[:,zi,:]
                last_member=np.broadcast_to(True,rising_columns.shape)
                continue
            src=np.moveaxis(raw,-1,0).astype(np.float32)/128
            si=silicon_fraction(silicon,x,y,lo,hi,pitch,detailed)
            if detailed and zi%7==0 and bottom-.05<z[zi]<top+.01:
                midpoint=silicon_fraction(silicon,x,y,lo,hi,pitch,False)
                probes.append(dict(z_nm=float(z[zi]*1000),
                                   three_point_vs_midpoint_abs_volume_um3=float(abs(si-midpoint).sum(dtype=np.float64)*pitch**3)))
            generated=cumulative_at_z(si,films,lo,hi)
            member=np.stack((src[0]>.5,si>.5))
            if last_member is not None:
                rises=member & ~last_member
                rising_columns |= rises
                rising_count += rises.sum(axis=(1,2))
            last_member=member
            ref=material_fractions(src)
            val=material_fractions(generated)
            if min(float(val.min()),float(ref.min())) < -2e-6:
                raise ValueError(f"Material fractions are not nested in plane {zi}")
            layer_original,layer_param = ref.reshape(4,-1),val.reshape(4,-1)
            moments["wafer"].update(layer_original,layer_param)
            interface=np.any(((src>1.e-6)&(src<1.-1.e-6))|((generated>1.e-6)&(generated<1.-1.e-6)),axis=0)
            moments["interface_cells"].update(ref[:,interface],val[:,interface])
            for name in active_regions:
                m=regions[name]
                moments[name].update(ref[:,m],val[:,m])
            for cap,ref_cap in zip(film_height_native,src[1:]):
                cap+=ref_cap
            si_column_native+=src[0]
            si_column_param+=si
            slice_original[:,zi,:]=ref[:,yidx,:]
            slice_parametric[:,zi,:]=val[:,yidx,:]
        si_heights=[(native.origin[2]+v*pitch)*1000 for v in (si_column_native,si_column_param)]
        trench=regions["trench_bottom"]
        result = dict(source=str(Path(source).resolve()),source_sha256=native.meta["source_sha256"],
                      material_comparison={k:m.result(pitch) for k,m in moments.items()},
                      input_shape_xyz=list(map(int,native.shape)), voxel_pitch_nm=pitch*1000,
                      trench_equivalent_si_height_nm=stats((si_heights[1]-si_heights[0])[trench]),
                      rising_silicon_crossings=dict(native=int(rising_count[0]),parametric=int(rising_count[1]),
                          native_columns=int(rising_columns[0].sum()),parametric_columns=int(rising_columns[1].sum()),
                          overlapping_columns=int((rising_columns[0] & rising_columns[1]).sum()),
                          rule="Count adjacent footprint-averaged Si fractions changing from <=0.5 to >0.5 with increasing Z."),
                      xy_fraction_rule="exact polygon/pixel intersection for silicon at each sampled Z",
                      z_fraction_rule="three-point Gauss-Legendre or midpoint per voxel, split at common substrate bottom and silicon top",
                      z_quadrature_points_per_segment=3 if detailed else 1, z_quadrature_checks=probes,
                      film_fraction_rule="exact vertical column integration at each of 2×2 Gauss XY nodes; single center sample in quick mode",
                      holdout_y_um=[list(interval) for interval in holdout_y_um],
                      holdout_note="Regional geometry statistics use supplied fit holdout intervals. Remaining statistics replay the fitted sample.",
                      fraction_reference="Native material occupations in 1/128 units at original voxel centers and footprints.",
                      contour_reference="Interpolated native silicon fraction equal to 0.5 on each chosen horizontal section.",
                      geometry_limit="Native cell volume fractions constrain, but do not identify subvoxel interface shape. Z quadrature indicators are numerical sensitivity checks.")
        if films:
            fitted_oxide,fitted_top=film.heights(x[None,:],y[:,None])
            ox,cap=[(native.origin[2]+v*pitch)*1000 for v in film_height_native]
            e1=fitted_oxide*1000-ox
            e2=fitted_top*1000-cap
            errors=dict(oxide_top=e1, nitride_top=e2, nitride_thickness=e2-e1)
            result["film_height_error_nm"]={k:stats(v) for k,v in errors.items()}
            if holdout_y_um:
                held=np.zeros(y.shape,dtype=bool)
                for lo,hi in holdout_y_um:
                    held|=(y>=lo)&(y<hi)
                result["film_height_in_silicon_heldout_y_nm"]={k:stats(v[held,:]) for k,v in errors.items()}
        measurement,overlays,traces,local_view=compare_sections(native,silicon,x,y,pitch,detailed,out,holdout_y_um)
        result.update(measurement)
        if detailed:
            plots(out,dict(z_nm=z*1000,low_nm=bottom*1000,top_nm=top*1000),overlays,traces,x,y,
                  slice_original,slice_parametric,[v[yidx] for v in si_heights],local_view)
            np.savez_compressed(out/"central_material_section.npz",x_um=x,y_um=y[yidx],z_um=z,
                                native_fraction=slice_original,parametric_fraction=slice_parametric)
        result["elapsed_s"]=time.perf_counter()-started
        dest=out/"geometry_validation.json"
        temporary=dest.with_suffix(".tmp")
        temporary.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
        temporary.replace(dest)
        return result
    finally:
        native.h.close()


def summarize_runs(geometry_folder):
    """Summarize the fixed demonstration cases without changing their raw validation files."""
    geometry_folder=Path(geometry_folder)
    cases=(
        ("base", "budget0"),
        ("64 coefficients", "budget64"),
        ("256 coefficients", "budget256"),
        ("512 coefficients", "budget512_quick"),
        ("512 coefficients, detailed", "budget512"),
        ("512 coefficients, cap regularized", "cap_regularized512"),
        ("independent wafer, re-fitted", "independent_refit"),
        ("independent wafer, frozen parameters", "independent_frozen"),
    )
    rows=[]
    for method,folder in cases:
        file=geometry_folder/folder/"geometry_validation.json"
        if not file.is_file():
            continue
        data=json.loads(file.read_text(encoding="utf8"))
        si=data["material_comparison"]["wafer"]["materials"]["Si"]
        zmax=max(s["z_nm"] for s in data["edge_CD_LER"])
        edge=[r["edge_error_nm"]["rms"] for r in data["edge_CD_LER"] if r["side"] in ("L","R")
              and r["z_nm"]==zmax and r["edge_error_nm"]["rms"] is not None]
        p95=[max((q for d in ("native_to_parametric","parametric_to_native")
                  if (q:=r[d]["distance_nm"]["p95_abs"]) is not None),default=None) for r in data["contour_distance"]]
        rows.append(dict(case=method,source_sha256=data["source_sha256"],relative_path=file.relative_to(geometry_folder).as_posix(),
                         z_quadrature=data["z_quadrature_points_per_segment"],
                         native_si_um3=si["native_volume_um3"],silicon_abs_fraction_error_um3=si["integrated_absolute_error_um3"],
                         silicon_abs_fraction_error_pct=100*si["integrated_absolute_error_um3"]/si["native_volume_um3"],
                         trench_height_p95_abs_nm=data["trench_equivalent_si_height_nm"]["p95_abs"],
                         long_edge_highest_z_nm=zmax,near_top_edge_RMS_max_nm=max(edge,default=None),
                         shallow_slice_contour_p95_nm=p95[0],near_top_slice_contour_p95_nm=p95[-1]))
    if rows:
        with (geometry_folder/"geometry_summary.csv").open("w",encoding="utf-8-sig",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows
