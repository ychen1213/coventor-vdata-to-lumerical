"""Run matched 532 nm RCWA checks on exported XY contours of bare silicon."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from edge_profiles import EdgeProfiles
from generalization.rcwa_matrix import K, native_path, record
from rcwa_backend import export, read_json, solve, write_json


ROOT = Path(__file__).resolve().parent
CASE_TAGS = {"strong20": "rough20", "finish025_10": "low25_10"}


class ExportSections:
    def __init__(self, profiles, tolerance_nm):
        self.profiles = profiles
        self.tolerance_um = tolerance_nm / 1000

    def section(self, z):
        polygon = self.profiles.section(z)
        if self.tolerance_um == 0:
            return polygon
        return polygon.simplify(self.tolerance_um, preserve_topology=True)


def run(case, tolerance_nm):
    if not 0 <= tolerance_nm < float("inf"):
        raise ValueError("The simplification tolerance must be finite and non-negative")
    prior = ROOT / "generalization/rcwa" / case
    reference_geometry = read_json(prior / "original/manifest.json")
    native_result = native_path(prior)
    source = read_json(prior / "retained_model/retained.json")
    package = ROOT / "horizontal_edges/packages" / CASE_TAGS[case] / "full.npz"
    model = EdgeProfiles.load(package)
    if model.source_sha256 != source["source_sha256"] or model.channel != 0 or model.z_stride != 1:
        raise ValueError("Expected every native silicon plane of the matched reference")
    if source["layer_channels"] != [0] or not model.section(model.origin[2]).equals(model.cell):
        raise ValueError("This matched comparison expects bare silicon on a silicon substrate")
    label = f"xy_{tolerance_nm:g}nm".replace(".", "p")
    out = ROOT / "horizontal_edges/optics" / case / label
    dest = out / "geometry"
    native_bounds = reference_geometry["case"]["bounds_um"]
    planes = reference_geometry["interfaces_um"]
    n = len(planes)
    if any(abs(x-y) > 1e-10 for x,y in zip(native_bounds[:4],model.bounds)):
        raise ValueError("Reference cell and profile package have different lateral bounds")
    identity = {"tolerance_nm": tolerance_nm, "profile_file": str(package),
                "package_sha256": hashlib.sha256(package.read_bytes()).hexdigest(),
                "source_sha256": model.source_sha256, "native_manifest": str(prior / "original/manifest.json"),
                "interfaces_um": planes, "z_stride": model.z_stride}
    if (dest / "manifest.json").is_file():
        result = read_json(dest / "manifest.json")
        if result["source"].get("profile_inputs") != identity:
            raise ValueError("Different inputs already occupy this output directory")
    else:
        settings = {"bounds_um": native_bounds[:4],
                    "rcwa": {"source_extent_um": native_bounds[4:],
                             "interfaces_um": {str(n): planes}}}
        result = export(settings, ExportSections(model, tolerance_nm), None, dest,
                        layers=n, matched=True, tag="profile")
        result["source"].update(kind="native_occupation_profile", profile_inputs=identity)
        write_json(dest / "manifest.json", result)
    candidate = solve(result, K)
    record(out, native_result, candidate)
    numbers = result["source"]["groups"]["silicon"]
    summary = read_json(out / "comparison.json")
    summary.update(profile=identity, vertices=numbers["vertices"], objects=numbers["objects"],
                   partition_bytes=(dest / "silicon/partition.mat").stat().st_size,
                   solver_seconds=read_json(candidate / "report.json")["simulation_run_time"])
    write_json(out / "comparison.json", summary)
    return summary


def summarize():
    """Read the emitted arrays as Lumerical does and summarize completed paired runs."""
    base = ROOT / "horizontal_edges/optics"
    rows = []
    for path in sorted(base.glob("*/*/comparison.json")):
        case = path.parent.parent.name
        data = read_json(path)
        if case not in CASE_TAGS or "profile" not in data:
            continue
        native = ROOT / "generalization/rcwa" / case
        compact = read_json(native / "after/comparison.json")
        original_mat = native / "original/silicon/partition.mat"
        output_mat = path.parent / "geometry/silicon/partition.mat"
        with h5py.File(original_mat) as a, h5py.File(output_mat) as b:
            matches = {k: a[k].shape == b[k].shape and np.array_equal(a[k][...], b[k][...])
                       for k in ("v", "o", "m", "zv", "isrect")}
            original_vertices = a["v"].shape[1]
        before = read_json(native_path(native)/"report.json")
        after = read_json(data["candidate"])
        rows.append({"case": case, "xy_tolerance_nm": data["profile"]["tolerance_nm"],
                     "native_vdata_sha256": data["profile"]["source_sha256"],
                     "profile_bytes": Path(data["profile"]["profile_file"]).stat().st_size,
                     "original_silicon_vertices": original_vertices, "export_silicon_vertices": data["vertices"],
                     "original_partition_bytes": original_mat.stat().st_size, "export_partition_bytes": output_mat.stat().st_size,
                     "native_array_equality": matches, "native_comparison_file": str(path),
                     "passes": data["passes"], "position_error_nm": max(r["position_error_nm"] for r in data["rows"]),
                     "curve_error_pct": max(r["curve_error_pct"] for r in data["rows"]),
                     "previous_compact_position_nm": max(r["position_error_nm"] for r in compact["rows"]),
                     "previous_compact_curve_pct": max(r["curve_error_pct"] for r in compact["rows"]),
                     "candidate_solver_seconds": data["solver_seconds"],
                     "reference_solver_seconds": before["simulation_run_time"],
                     "reference_configure_import_s": before["stages_s"]["configure_and_import"],
                     "candidate_configure_import_s": after["stages_s"]["configure_and_import"],
                     "reference_run_wall_s": before["stages_s"]["run_rcwa_wall"],
                     "candidate_run_wall_s": after["stages_s"]["run_rcwa_wall"]})
    write_json(base / "summary.json", {"wavelength_nm": 532, "K": K, "lateral_mesh": [256, 448],
                                      "numerical_aperture": 0.6, "rows": rows})


def verify_production():
    """Compare the production CLI's geometry to that actually used by the study."""
    from horizontal_model import fit, generate

    base = ROOT / "horizontal_edges/optics"
    records = []
    for case in CASE_TAGS:
        source = read_json(ROOT / "generalization/rcwa" / case / "retained_model/retained.json")
        with TemporaryDirectory(dir=base) as temporary:
            work = Path(temporary)
            package = fit(source["source_file"], work / "model")
            for item in sorted((base / case).glob("*/geometry/manifest.json")):
                manifest = read_json(item)
                tolerance = manifest["source"]["profile_inputs"]["tolerance_nm"]
                out = work / item.parent.parent.name
                normal = generate(package, out, simplify_nm=tolerance)
                if normal["case"] != manifest["case"] or normal["interfaces_um"] != manifest["interfaces_um"]:
                    raise ValueError("Solver geometry extents or interface list differ")
                with h5py.File(item.parent / "silicon/partition.mat") as a, h5py.File(out / "silicon/partition.mat") as b:
                    matches = {k: np.array_equal(a[k][...], b[k][...]) for k in ("v", "o", "m", "zv", "isrect")}
                    if not all(matches.values()):
                        raise ValueError(f"Optical study and production geometry differ on {case} {tolerance}: {matches}")
                records.append(dict(case=case, xy_tolerance_nm=tolerance, equal_arrays=matches,
                                    identical_interfaces=True, identical_cell=True))
    write_json(base / "production_check.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[*CASE_TAGS, "summary", "verify-production"])
    parser.add_argument("--xy-tolerance-nm", type=float, default=0.)
    args = parser.parse_args()
    if args.case == "summary":
        summarize()
    elif args.case == "verify-production":
        verify_production()
    else:
        run(args.case, args.xy_tolerance_nm)
