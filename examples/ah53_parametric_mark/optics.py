"""Compare registered scan curves, complex amplitudes and film differences."""

import csv
from pathlib import Path

import numpy as np

from rcwa_backend import write_json
from pupil import coefficients, describe_pair, load, signal

POSITION_LIMIT_NM = .10
CURVE_LIMIT_PCT = 1.


def _relative(error, scale):
    return 100*float(error)/scale if scale > 1e-12 else None


def _passed(rows):
    return all(r["axial_position_error_nm"] is not None and r["curve_error_pct"] is not None
               and r["axial_position_error_nm"]<=POSITION_LIMIT_NM and r["curve_error_pct"]<=CURVE_LIMIT_PCT
               for r in rows)


def compare_models(native_flat, native_varied, fitted_flat, fitted_varied, out):
    cases = [load(p, .6) for p in (native_flat,native_varied,fitted_flat,fitted_varied)]
    ref = cases[0].report
    for c in cases[1:]:
        r = c.report
        if any(r[k]!=ref[k] for k in ("phase_reference","incidence","region_um","wavelength_nm",
                                     "num_k","actual_orders_nm","lateral_mesh","interfaces_um")):
            raise ValueError("Validation uses the same RCWA discretization, angles and phase references")
    modes = cases[0].modes
    axis = {(-5,0),(5,0)}
    if not axis.issubset(modes):
        raise ValueError("Reference solver did not return both axial target orders")
    phase = 2*np.pi*np.arange(4096)/4096
    sample, difference, order_data, curves_out = [], [], [], {}
    for p in ("s","p"):
        traces = []
        for c in cases:
            h, _, dc = coefficients(c,p,modes)
            traces.append(signal(h,dc,phase))
        curves_out[p+"_native_flat"], curves_out[p+"_native_varied"], curves_out[p+"_fit_flat"], curves_out[p+"_fit_varied"] = traces
        for i,label in enumerate(("flat","varied")):
            actual, fitted = cases[i], cases[i+2]
            scan = describe_pair(actual,fitted,axis,axis,p,5)
            error = np.max(np.abs(traces[i+2]-traces[i]))
            sample.append({"shape":label, "polarization":p,
                           "axial_position_error_nm":None if scan["pair_shift_nm"] is None else abs(scan["pair_shift_nm"]),
                           "curve_error_pct":_relative(error,np.max(np.abs(traces[i]))),
                           "curve_error_abs_pp":100*float(error),
                           "reflectance_error_pp":scan["delta_R_pp"],
                           "axis_max_abs_complex_error":scan["max_axial_target_delta_S"]})
        native_effect, fit_effect = traces[1]-traces[0], traces[3]-traces[2]
        error = np.max(np.abs(fit_effect-native_effect))
        a,b = [describe_pair(l,r,axis,axis,p,5) for l,r in (cases[:2],cases[2:])]
        period = a["pair_period_nm"]
        shifts = [a["pair_shift_nm"],b["pair_shift_nm"]]
        shift_error = None if None in shifts else abs((shifts[1]-shifts[0]+period/2)%period-period/2)
        difference.append({"polarization":p, "native_position_nm":a["pair_shift_nm"], "fitted_position_nm":b["pair_shift_nm"],
                           "axial_position_error_nm":shift_error, "curve_error_pct":_relative(error,np.max(np.abs(native_effect))),
                           "curve_error_abs_pp":100*float(error), "native_reflectance_effect_pp":a["delta_R_pp"],
                           "fitted_reflectance_effect_pp":b["delta_R_pp"]})
        for n,m in sorted(axis):
            a,b,c,d = [v.amplitudes[p][n,m] for v in cases]
            order_data.append({"polarization":p,"n":n,"m":m,
                               **{name:[z.real,z.imag] for name,z in zip(("native_flat","native_varied","fitted_flat","fitted_varied"),(a,b,c,d))},
                               "film_effect_complex_error":abs((d-c)-(b-a))})
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"scan_curves.npz",x_nm=phase*(cases[0].period[0]/(4*np.pi)),**curves_out)
    value = {"k_actual":ref["num_k"],"wavelength_nm":ref["wavelength_nm"],"retained_nonzero_orders":len(modes),
             "positions_compared_at_same_scan_origin":True,"samples":sample,"film_effect":difference,
             "position_limit_nm":POSITION_LIMIT_NM,"curve_limit_pct":CURVE_LIMIT_PCT,
             "pass_sample":_passed(sample),"pass_film_effect":_passed(difference),"order_data":order_data,
             "native_reports":[str(c.folder/"report.json") for c in cases]}
    write_json(out/"optics.json",value)
    return value


def sweep_metrics(manifests, out):
    rows = []
    for label, number, source in manifests:
        c = load(source,.6)
        if not rows:
            first = c
        common = c.modes & first.modes
        for p in ("s","p"):
            axis = {(-5,0),(5,0)}
            a = describe_pair(first,c,axis,axis,p,5)
            d = describe_pair(first,c,common,common,p,5)
            rows.append({"parameter":label, "value":number, "polarization":p,
                         "baseline_difference_position_nm":a["pair_shift_nm"],
                         "baseline_difference_curve_peak_pp":d["dark_max_delta_pp"],
                         "reflectance_percent":100*c.total[p],"inner_s":c.report["simulation_run_time"],
                         "source_report":str(source/"report.json")})
    with Path(out).open("w",encoding="utf-8-sig",newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
