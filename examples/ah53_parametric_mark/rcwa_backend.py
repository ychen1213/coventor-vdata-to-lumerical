"""Export layered material polygons and run the existing native Lumerical adapter."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Polygon, box

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "AH53_RCWA_Multifilm_Convergence"
for folder in ("z", "lateral", "signals"):
    sys.path.insert(0, str(PREVIOUS / folder))

LOWER_REFERENCE, UPPER_REFERENCE = -.36, .635
BOTTOM, TOP = -.45, .70
K_DEFAULT = 217
K_HIGH = 321
PLANAR_VARIED = "1472e0ddbede229368c5dfd223d76949bee23f59128a79ee06e8752c141c33b9"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def baseline_interfaces():
    return {str(n): read_json(PREVIOUS / "adaptive/geometry" / f"adaptive_{n}" / "manifest.json")["interfaces_um"]
            for n in (60, 80)}


def film_coordinates(bounds, step=.010):
    x0, x1, y0, y1 = bounds
    x = np.linspace(x0, x1, max(2, round((x1-x0)/step)+1))
    y = np.linspace(y0, y1, max(2, round((y1-y0)/step)+1))
    return x, y


def film_polygons(height, z, x, y, cell):
    import contourpy
    from shapely import make_valid, union_all
    from sections import polygons

    if z < height.min():
        return cell
    if z >= height.max():
        return Polygon()
    c = contourpy.contour_generator(x=x, y=y, z=height, quad_as_tri=True, fill_type="OuterOffset")
    data, offsets = c.filled(z, height.max()+1)
    parts = []
    for xy, idx in zip(data, offsets):
        rings = [xy[i:j] for i,j in zip(idx, idx[1:])]
        parts.extend(polygons(make_valid(Polygon(rings[0], rings[1:]))))
    return union_all(parts).simplify(0, preserve_topology=True)


def layer_grid(model, silicon, heights, layers, fixed):
    rcwa=model["rcwa"]
    fit_z=np.asarray(rcwa["interfaces_um"][str(layers)],dtype=float)
    if "source_extent_um" in rcwa:
        if fixed:
            if rcwa.get("nitride_shift_nm",0.):
                raise ValueError("For a new source, use automatic Z planes for a thickness scan")
            return fit_z
        lo,hi=rcwa["source_feature_um"]
        old_top,old_depth=np.array(rcwa["silicon_origin_parameters"])/1000
        top,depth=silicon.top_um,silicon.depth_um
        silicon_planes=fit_z[(fit_z>=lo-1e-10)&(fit_z<=min(hi,old_top)+1e-10)]
        edges=[fit_z[0],fit_z[-1],top,*list(top+(silicon_planes-old_top)*depth/old_depth)]
        for h in heights:
            low,high=float(h.min()),float(h.max())
            n=max(1,min(80,int(np.ceil((high-low)/.00025))))
            edges.extend(np.linspace(low,high,n+1))
        values=np.unique(np.round(edges,12))
        if values[0]<fit_z[0] or values[-1]>fit_z[-1]:
            raise ValueError("The tuned material stack leaves the optical reference interval")
        return values
    if fixed:
        planes=fit_z
        shift = rcwa.get("nitride_shift_nm",0.)/1000
        planes[(planes > .560) & (planes < .585)] += shift
        if np.any(np.diff(planes) <= 0):
            raise ValueError("The tuned nitride planes overlap another interface; regenerate the Z grid")
        return np.round(planes,12)
    original = fit_z[(fit_z >= .190) & (fit_z <= .500)]
    top = getattr(silicon, "top_um", model["silicon"].get("top_nm", 500.)/1000)
    depth = getattr(silicon, "depth_um", model["silicon"].get("depth_nm", 300.)/1000)
    edges = [LOWER_REFERENCE, UPPER_REFERENCE, top, top-depth-.010]
    edges.extend(top+(original-.5)*(depth/.300))
    for h in heights:
        low, high = float(h.min()), float(h.max())
        edges.extend([low, high])
        edges.extend(np.arange(np.ceil(low/.00025), np.floor(high/.00025)+1)*.00025)
    values = np.unique(np.round(edges, 12))
    if values[0] < LOWER_REFERENCE or values[-1] > UPPER_REFERENCE:
        raise ValueError("Requested geometry exceeds fixed RCWA phase reference planes")
    return values


def export(model, silicon, films, out, *, flat=False, layers=60, matched=False, tag="parametric"):
    from planar import merged
    from sections import save_mat

    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    bounds = model["bounds_um"]
    cell = box(bounds[0], bounds[2], bounds[1], bounds[3])
    x, y = film_coordinates(bounds)
    heights = [] if films is None else films.heights(x[None, :], y[:, None], flat=flat)
    if len(heights) and flat and matched and model["source"]["sha256"] == PLANAR_VARIED:
        shift = model["rcwa"].get("nitride_shift_nm", 0.)/1000
        heights = (.540, .570+shift)
    if len(heights):
        h1, h2 = (np.broadcast_to(np.asarray(h, float), (len(y), len(x))) for h in heights)
        one=getattr(films,"layer_count",2)==1
        if not np.isfinite(h1).all() or not np.isfinite(h2).all() or (not one and np.any(h2 <= h1)):
            raise ValueError("Film surfaces must be finite and separated by positive thickness")
        top = getattr(silicon, "top_um", model["silicon"].get("top_nm", 500.)/1000)
        high=model["rcwa"]["interfaces_um"][str(layers)][-1]
        if np.min(h1)<top-1e-9 or np.max(h2)>=high:
            raise ValueError("Oxide must cover the silicon crest and the stack must stay below the upper phase reference")
        heights = (h1,) if one else (h1, h2)
    planes = layer_grid(model, silicon, heights, layers, matched)
    zextent=model["rcwa"].get("source_extent_um",[BOTTOM,TOP])
    stack = np.r_[zextent[0],planes]
    groups = {name: [] for name in ("silicon","films")}
    previous = [{} for _ in range(3)]
    for lo, hi in zip(stack[:-1], stack[1:]):
        z = (lo+hi)/2
        si = silicon.section(z)
        if not si.is_valid or (not si.is_empty and not cell.buffer(1e-9).covers(si)):
            raise ValueError(f"Invalid silicon cross-section at Z={z:.9g} um")
        cross_sections = [si if si.is_empty or cell.covers(si) else si.intersection(cell)]
        cross_sections.extend(film_polygons(h, z, x, y, cell) for h in heights)
        for material, shape in enumerate(cross_sections):
            group = groups["silicon" if material == 0 else "films"]
            previous[material] = merged(group, previous[material], material, shape, float(lo), float(hi))

    # Use nested caps with the original Lumerical priority: Si > oxide > nitride.
    scripts = []
    package = {}
    for name, rows in groups.items():
        if rows:
            folder = out / name
            folder.mkdir(exist_ok=True)
            save_mat(folder, rows, bounds, name)
            scripts.append(folder / "import_slices.lsf")
            package[name] = {"objects":len(rows), "vertices":sum(len(p.exterior.coords)-1 for _,p,_,_ in rows),
                             "sha256":hashlib.sha256((folder/"partition.mat").read_bytes()).hexdigest()}
    entry = out / "import_stack.lsf"
    entry.write_text("\n".join(f'feval("{p.as_posix()}");' for p in scripts), encoding="utf-8")
    old = read_json(out/"manifest.json") if (out/"manifest.json").is_file() else {}
    manifest = {
        "sub":layers, "models":{tag:str(entry)}, "interfaces_um":planes.tolist(),
        "case":{"bounds_um":[*bounds,*zextent], "wavelength_nm":532,
                "target_orders":[[i,j] for i in (-5,-1,0,1,5) for j in (-1,0,1)]},
        "source":{"kind":"parametric", "groups":package, "flat":flat},
        "results":old.get("results",str(out/"runs")),
    }
    write_json(out/"manifest.json", manifest)
    return manifest


def solve(manifest, k=K_DEFAULT, save=True):
    from resources import memory_slot
    from study import execute

    tag, = manifest["models"]
    out=Path(manifest["results"])/f"s{manifest['sub']}_k{k}_x256_y448"/tag
    report=out/"report.json"
    if report.is_file() and read_json(report).get("status")=="completed" and (out/"optical_results.mat").is_file():
        execute(manifest,tag,k,256,448,5400,12,save)
        return out
    reserve = 9.5 if k > 250 else 8.5 if manifest["sub"] >= 80 else 7.
    with memory_slot(True, reserve):
        execute(manifest, tag, k, 256, 448, 5400, 12, save)
    return out


def preserve_native_silicon(manifest, reference_manifest, output):
    reference_manifest = Path(reference_manifest).resolve()
    original = read_json(reference_manifest)
    if original["sub"]!=manifest["sub"] or original["case"]!=manifest["case"]:
        raise ValueError("Original silicon package and film model must share the same cell and layer budget")
    source_geometry=reference_manifest.parent/"silicon/import_slices.lsf"
    partition=source_geometry.with_name("partition.mat")
    candidate_lsf=Path(next(iter(manifest["models"].values())))
    film_geometry=candidate_lsf.parent/"films/import_slices.lsf"
    if not source_geometry.is_file() or not partition.is_file() or not film_geometry.is_file():
        raise FileNotFoundError("The paired model needs the original silicon and generated film packages")
    staged=dict(manifest)
    out=Path(output).resolve()
    out.mkdir(exist_ok=True,parents=True)
    script=out/"import_stack.lsf"
    script.write_text("\n".join(f'feval("{p.as_posix()}");' for p in (source_geometry,film_geometry)),encoding="utf-8")
    staged["models"]={"parametric_film_only":str(script)}
    staged["source"]={**manifest["source"],"original_silicon":original["source"]["bare_si_sha"],
                       "silicon_partition_sha256":hashlib.sha256(partition.read_bytes()).hexdigest()}
    staged["results"]=str(out/"runs")
    write_json(out/"manifest.json",staged)
    return staged


def reference(tag, layers, k):
    root = PREVIOUS/"adaptive/runs" if k == K_DEFAULT else HERE/"native_higher"
    return root/f"s{layers}_k{k}_x256_y448"/(f"flat_{layers}" if tag == "flat" else f"adaptive_{layers}")
