"""Fit a planarizing oxide interface and a positive nitride thickness from native VDATA."""

import numpy as np


OXIDE = "/Oxides/SiO2_TEOS"
NITRIDE = "/Nitrides/Si3N4_LPCVD"
FILM_COEFFICIENTS = ("film_oxide_nm", "film_nitride_nm")
VOXEL_FULL = 128


def _basis(coords, lo, hi):
    phase = 2 * np.pi * (np.asarray(coords, dtype=float) - lo) / (hi - lo)
    return np.stack((np.ones_like(phase), np.cos(phase), np.sin(phase)), axis=-1)


class Film:
    """Evaluate the two shared, single-valued boundaries in wafer coordinates."""

    def __init__(self, params, coeff):
        self.present = bool(params["present"])
        self.bounds_um = tuple(map(float, params["bounds_um"]))
        x0, x1, y0, y1 = self.bounds_um
        if not np.isfinite(self.bounds_um).all() or not (x0 < x1 and y0 < y1):
            raise ValueError("Film XY bounds must be finite and increasing")
        self.matrices_nm = ()
        self.calibration = None
        if self.present:
            matrices = []
            for key, mean_key, scale_key in zip(
                FILM_COEFFICIENTS,
                ("oxide_top_nm", "nitride_thickness_nm"),
                ("oxide_variation_scale", "nitride_variation_scale"),
            ):
                modes = np.asarray(coeff[key], dtype=float)
                mean, scale = float(params[mean_key]), float(params[scale_key])
                if modes.shape != (8,) or not np.isfinite(modes).all() or not np.isfinite([mean, scale]).all() or scale < 0:
                    raise ValueError(f"Invalid Fourier modes, mean or variation scale for {key}")
                matrices.append(np.r_[mean, scale * modes].reshape(3, 3))
            self.matrices_nm = tuple(matrices)
            if params.get("section_area_calibration",False):
                self._unscaled = [np.r_[0.,coeff[k]].reshape(3,3) for k in FILM_COEFFICIENTS]
                self._scales = [float(params[k]) for k in ("oxide_variation_scale","nitride_variation_scale")]
                self.calibration=tuple(np.asarray(coeff[k],dtype=float) for k in
                    ("film_oxide_section_curve","film_top_section_curve"))
                for curve in self.calibration:
                    if curve.ndim!=2 or curve.shape[1]!=2 or not np.isfinite(curve).all() or np.any(np.diff(curve,axis=0)<=0):
                        raise ValueError("Film section curves must be strictly ordered two-column tables")
            self.validate()

    def lower_oxide_um(self):
        if not self.present:
            return None
        oxide = self.matrices_nm[0].ravel()
        return float((oxide[0] - abs(oxide[1:]).sum()) / 1000)

    def validate(self, silicon_top_um=None, reference_z_um=None):
        if not self.present:
            return
        oxide, nitride = (m.ravel() for m in self.matrices_nm)
        top = oxide + nitride
        top_upper = (top[0] + abs(top[1:]).sum()) / 1000
        if nitride[0] <= abs(nitride[1:]).sum():
            raise ValueError("Nitride thickness needs a positive lower bound across the entire mark")
        if silicon_top_um is not None and self.lower_oxide_um() < float(silicon_top_um) - 1e-12:
            raise ValueError("The oxide cap must lie above the silicon")
        if reference_z_um is not None and top_upper >= float(reference_z_um):
            raise ValueError("The top of the nitride may reach the optical phase reference plane")

    def heights(self, x_um, y_um, flat=False):
        """Return oxide and nitride top elevations in µm, broadcasting over X and Y."""
        if not self.present:
            return None, None
        if flat:
            shape = np.broadcast_shapes(np.shape(x_um), np.shape(y_um))
            oxide, nitride = (np.full(shape, m[0, 0] / 1000) for m in self.matrices_nm)
        else:
            x0, x1, y0, y1 = self.bounds_um
            bx, by = _basis(x_um, x0, x1), _basis(y_um, y0, y1)
            oxide, nitride = (np.einsum("...i,ij,...j->...", by, m, bx) / 1000 for m in self.matrices_nm)
            if self.calibration:
                dev_oxide, dev_nitride = (np.einsum("...i,ij,...j->...",by,m,bx)/1000 for m in self._unscaled)
                top=apply_area_curve(dev_oxide+dev_nitride,self.calibration[1],0.)
                cap=apply_area_curve(dev_oxide,self.calibration[0],0.)
                oxide=self.matrices_nm[0][0,0]/1000+self._scales[0]*cap
                nitride=self.matrices_nm[1][0,0]/1000+self._scales[1]*(top-cap)
        return oxide, oxide + nitride


def apply_area_curve(height, curve, mean):
    x,y = curve.T
    q = (height-mean)*1000
    remapped = np.interp(q,x,y)
    remapped += np.minimum(q-x[0],0)+np.maximum(q-x[-1],0)
    return mean+remapped/1000


def native_heights(field):
    """Measure both caps by integrating exact cumulative fractions in every XY column."""
    nx, ny, nz = map(int, field.shape)
    origin_um = np.asarray(field.origin, dtype=float)
    x = origin_um[0] + (np.arange(nx) + .5) * field.pitch
    y = origin_um[1] + (np.arange(ny) + .5) * field.pitch
    counts = np.zeros((ny, nx, 2), dtype=np.uint32)
    increases = np.zeros((ny, nx, 2), dtype=bool)
    partial_seen = np.zeros_like(increases)
    multiple_partial = np.zeros_like(increases)
    prev = np.full((ny, nx, 2), VOXEL_FULL, dtype=np.uint8)
    silicon_top_um = None
    for k in range(nz):
        plane = field.ds[k]
        si = plane[..., 0]
        cumulative = plane[..., 1:]
        if (cumulative[..., 1].max() > VOXEL_FULL
                or np.any(si > cumulative[..., 0]) or np.any(cumulative[..., 0] > cumulative[..., 1])):
            raise ValueError(f"Unordered material fractions at native Z index {k}")
        if si.any():
            silicon_top_um = float(origin_um[2] + (k + 1) * field.pitch)
        increases |= cumulative > prev
        partial = (cumulative > 0) & (cumulative < VOXEL_FULL)
        multiple_partial |= partial_seen & partial
        partial_seen |= partial
        counts += cumulative
        if not k and np.any(cumulative != VOXEL_FULL):
            raise ValueError("Expected the covered mark to start at a fully occupied substrate")
        prev = cumulative
    failures = dict(nonmonotone_columns=increases.sum(axis=(0, 1)).tolist(),
                    multiple_partial_columns=multiple_partial.sum(axis=(0, 1)).tolist())
    if any(any(v) for v in failures.values()):
        raise ValueError(f"Expected planarized caps with one crossing per XY column. Found {failures}")
    h_oxide, h_top = np.moveaxis(origin_um[2] + counts * (field.pitch / VOXEL_FULL), -1, 0)
    if silicon_top_um is None or h_oxide.min() < silicon_top_um - 1e-10 or np.any(h_top <= h_oxide):
        raise ValueError("The native stack lacks an ordered filled oxide and nitride cap over silicon")
    audits = dict(**failures, columns=nx * ny, silicon_occupied_top_cell_upper_um=silicon_top_um,
                  cap_columns_reach_export_ceiling=(prev == VOXEL_FULL).sum(axis=(0, 1)).tolist(),
                  native_height_increment_nm=1000 * field.pitch / VOXEL_FULL)
    return x, y, h_oxide, h_top, audits


def _statistics(residual_nm):
    peak = np.abs(residual_nm)
    return dict(points=int(residual_nm.size), mean_signed_nm=float(residual_nm.mean()),
                rms_nm=float(np.sqrt(np.mean(residual_nm**2))),
                p95_abs_nm=float(np.percentile(peak, 95)), max_abs_nm=float(peak.max()))


def _column_occupancy_errors(h_native, h_fit, pitch_um, bottom_um):
    """Compare the full voxel-occupancy arrays without calculating known-zero differences."""
    both = (*h_native, *h_fit)
    start = int(np.floor((min(h.min() for h in both) - bottom_um) / pitch_um))
    end = int(np.ceil((max(h.max() for h in both) - bottom_um) / pitch_um))
    l1 = np.zeros(2)
    signed = np.zeros(2)
    peak = np.zeros(2)
    for k in range(start, end):
        z = bottom_um + k * pitch_um
        base, cap, new_base, new_cap = (np.clip((h - z) / pitch_um, 0., 1.) for h in both)
        oxide_error = new_base - base
        nitride_error = (new_cap - new_base) - (cap - base)
        # Native Si occupancy is common when isolating film representation error.
        for j, err in enumerate((oxide_error, nitride_error)):
            l1[j] += np.abs(err).sum()
            signed[j] += err.sum()
            peak[j] = max(peak[j], float(abs(err).max()))
    return {
        name: dict(absolute_voxel_fraction_error_sum=float(l1[j]),
                   absolute_error_volume_um3=float(l1[j] * pitch_um**3),
                   signed_error_volume_um3=float(signed[j] * pitch_um**3),
                   peak_voxel_fraction_error=float(peak[j]))
        for j, name in enumerate(("oxide", "nitride"))
    }


def fit_films(field, holdout=None):
    """Return editable parameters, 16 real Fourier modes, and full-grid/held-out errors.

    An optional boolean Y-row mask selects the held-out rows. The delivered model
    is fitted on the whole sample. A second fit excludes the held-out rows to
    measure spatial generalization within the same sample.
    """
    x0, y0 = map(float, field.origin[:2])
    x1, y1 = map(float, field.upper[:2])
    bounds = [x0, x1, y0, y1]
    materials = {m["name"] for m in field.meta["materials"]}
    present = materials & {OXIDE, NITRIDE}
    params = dict(present=bool(present), bounds_um=bounds)
    if not present:
        return params, {}, dict(present=False)
    if present != {OXIDE, NITRIDE}:
        raise ValueError("Supported covered marks have planarizing SiO2 and a continuous Si3N4 layer")

    x, y, oxide, top, audit = native_heights(field)
    values_nm = (1000 * oxide, 1000 * (top - oxide))
    bx, by = _basis(x, x0, x1), _basis(y, y0, y1)
    unit_y = (y - y0) / (y1 - y0)
    held_out = (
        ((.12 <= unit_y) & (unit_y < .19)) | ((.65 <= unit_y) & (unit_y < .72))
        if holdout is None else np.asarray(holdout)
    )
    if held_out.shape != (len(y),) or held_out.dtype != bool or not held_out.any():
        raise ValueError("Film holdout must be a non-empty boolean mask of the Y rows")
    fit_rows = ~held_out
    if np.linalg.matrix_rank(bx) != 3 or np.linalg.matrix_rank(by[fit_rows]) != 3:
        raise ValueError("Film geometry has insufficient sampling for the 3 × 3 Fourier basis")
    px = np.linalg.pinv(bx).T
    y_all = np.linalg.pinv(by)
    y_train = np.linalg.pinv(by[fit_rows])
    fit = [np.asarray(y_all @ values @ px) for values in values_nm]
    holdout_residuals = []
    for values in values_nm:
        train = y_train @ values[fit_rows] @ px
        residual = by[held_out] @ train @ bx.T - values[held_out]
        holdout_residuals.append(residual)
    coeff = {key: matrix.ravel()[1:].copy() for key, matrix in zip(FILM_COEFFICIENTS, fit)}
    params.update(oxide_top_nm=float(fit[0][0, 0]), nitride_thickness_nm=float(fit[1][0, 0]),
                  oxide_variation_scale=1., nitride_variation_scale=1.)
    model = Film(params, coeff)
    model.validate(silicon_top_um=audit["silicon_occupied_top_cell_upper_um"])
    oxide_fit, top_fit = model.heights(x[None, :], y[:, None])
    thickness_fit, thickness = top_fit - oxide_fit, top - oxide
    native_summary = {
        name: dict(min_nm=float(1000 * h.min()), max_nm=float(1000 * h.max()),
                   mean_nm=float(1000 * np.mean(h)), rms_about_mean_nm=float(1000 * np.std(h)))
        for name, h in (("oxide_top", oxide), ("nitride_thickness", thickness), ("nitride_top", top))
    }
    audit.update(
        present=True, basis="outer product of [1, cos(2πu), sin(2πu)] for Y and X",
        fitted_coefficient_count=16, editable_mean_count=2,
        held_out_y_rows=int(held_out.sum()),
        held_out_y_centers_um=y[held_out].tolist(),
        native=native_summary,
        all_grid_fit={name: _statistics(delta) for name, delta in (
            ("oxide_top", 1000 * (oxide_fit - oxide)),
            ("nitride_thickness", 1000 * (thickness_fit - thickness)),
            ("nitride_top", 1000 * (top_fit - top)))},
        independent_y_holdout={name: _statistics(delta) for name, delta in zip(
            ("oxide_top", "nitride_thickness", "nitride_top"),
            (*holdout_residuals, holdout_residuals[0] + holdout_residuals[1]))},
        film_only_voxel_fraction_errors=_column_occupancy_errors(
            (oxide, top), (oxide_fit, top_fit), field.pitch, float(field.origin[2])),
        film_voxel_error_method="XY cell-center heights and exact vertical filled fractions, with native silicon held fixed",
    )
    return params, coeff, audit
