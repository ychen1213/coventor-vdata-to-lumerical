"""Fit globally planarizing oxide and an optional continuous nitride cap from VDATA."""

import numpy as np


OXIDE = "/Oxides/SiO2_TEOS"
NITRIDE = "/Nitrides/Si3N4_LPCVD"
FILM_COEFFICIENTS = ("film_oxide_nm", "film_nitride_nm")
VOXEL_FULL = 128
MAX_COMPACT_RMS_NM = .25


class UnsupportedFilmTopology(ValueError):
    """The source requires spatial material geometry to preserve its stack."""

    def __init__(self, message, diagnostics=None):
        self.diagnostics = diagnostics or {}
        super().__init__(message)


def _basis(coords, lo, hi, degree=1):
    phase = 2 * np.pi * (np.asarray(coords, dtype=float) - lo) / (hi - lo)
    terms = [np.ones_like(phase)]
    for order in range(1, degree+1):
        terms.extend((np.cos(order*phase), np.sin(order*phase)))
    return np.stack(terms, axis=-1)


class Film:
    """Evaluate the two shared, single-valued boundaries in wafer coordinates."""

    def __init__(self, params, coeff):
        self.present = bool(params["present"])
        self.layer_count = int(params.get("layer_count", 2 if self.present else 0))
        if self.layer_count not in (0,1,2) or self.present != bool(self.layer_count):
            raise ValueError("Unsupported compact film layer count")
        self.bounds_um = tuple(map(float, params["bounds_um"]))
        x0, x1, y0, y1 = self.bounds_um
        if not np.isfinite(self.bounds_um).all() or not (x0 < x1 and y0 < y1):
            raise ValueError("Film XY bounds must be finite and increasing")
        self.matrices_nm = ()
        self.calibration = None
        axes = np.asarray(params.get("fourier_orders_xy", (1,1)))
        if axes.shape != (2,) or np.any(axes != axes.astype(int)) or np.any((axes < 0)|(axes > 4)):
            raise ValueError("Compact film Fourier orders must be integers between 0 and 4")
        self.orders = tuple(int(v) for v in axes)
        shape = (2*self.orders[1]+1, 2*self.orders[0]+1)
        if self.present:
            matrices = []
            for key, mean_key, scale_key in zip(
                FILM_COEFFICIENTS[:self.layer_count],
                ("oxide_top_nm", "nitride_thickness_nm"),
                ("oxide_variation_scale", "nitride_variation_scale"),
            ):
                modes = np.asarray(coeff[key], dtype=float)
                mean, scale = float(params[mean_key]), float(params[scale_key])
                if modes.shape != (np.prod(shape)-1,) or not np.isfinite(modes).all() or not np.isfinite([mean, scale]).all() or scale < 0:
                    raise ValueError(f"Invalid Fourier modes, mean or variation scale for {key}")
                matrices.append(np.r_[mean, scale * modes].reshape(shape))
            if self.layer_count == 1:
                matrices.append(np.zeros(shape))
            self.matrices_nm = tuple(matrices)
            if params.get("section_area_calibration",False):
                if self.layer_count != 2:
                    raise ValueError("The paired section-area calibration uses two film interfaces")
                self._unscaled = [np.r_[0.,coeff[k]].reshape(shape) for k in FILM_COEFFICIENTS]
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
        if self.layer_count == 2 and nitride[0] <= abs(nitride[1:]).sum():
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
            bx, by = _basis(x_um, x0, x1, self.orders[0]), _basis(y_um, y0, y1, self.orders[1])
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


def native_heights(field, layer_count=2):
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
            raise UnsupportedFilmTopology("The bottom of the window is not a filled substrate")
        prev = cumulative
    failures = dict(nonmonotone_columns=increases.sum(axis=(0, 1)).tolist(),
                    multiple_partial_columns=multiple_partial.sum(axis=(0, 1)).tolist())
    h_oxide, h_top = np.moveaxis(origin_um[2] + counts * (field.pitch / VOXEL_FULL), -1, 0)
    audits = dict(**failures, columns=nx * ny, silicon_occupied_top_cell_upper_um=silicon_top_um,
                  cap_columns_reach_export_ceiling=(prev == VOXEL_FULL).sum(axis=(0, 1)).tolist(),
                  native_height_increment_nm=1000 * field.pitch / VOXEL_FULL,
                  layers=layer_count,
                  oxide_surface_range_nm=[1000*float(h_oxide.min()),1000*float(h_oxide.max())],
                  outer_surface_range_nm=[1000*float(h_top.min()),1000*float(h_top.max())],
                  oxide_columns_below_highest_silicon=int(np.count_nonzero(h_oxide < silicon_top_um-1e-10))
                  if silicon_top_um is not None else nx*ny,
                  nonpositive_nitride_columns=int(np.count_nonzero(h_top <= h_oxide)) if layer_count == 2 else 0)
    if (any(any(v) for v in failures.values()) or audits["oxide_columns_below_highest_silicon"]
            or audits["nonpositive_nitride_columns"]):
        raise UnsupportedFilmTopology(
            "Compact caps require one ordered interface in every XY column and oxide above the tallest silicon "
            f"(nonmonotone={failures['nonmonotone_columns']}, multiple partials={failures['multiple_partial_columns']}, "
            f"oxide below tallest Si={audits['oxide_columns_below_highest_silicon']}, "
            f"no nitride={audits['nonpositive_nitride_columns']})", audits)
    if layer_count == 1 and not np.array_equal(h_oxide,h_top):
        raise ValueError("Declared one film but found distinct second interface in occupancy data")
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


def _fit_fields(values_nm, bases, held_out):
    bx, by = bases
    train_y = by[~held_out]
    if np.linalg.matrix_rank(bx) != bx.shape[1] or np.linalg.matrix_rank(train_y) != by.shape[1]:
        return None
    px = np.linalg.pinv(bx).T
    y_all = np.linalg.pinv(by)
    y_train = np.linalg.pinv(train_y)
    fit = [y_all @ values @ px for values in values_nm]
    held = [by[held_out] @ (y_train @ values[~held_out] @ px) @ bx.T - values[held_out] for values in values_nm]
    return fit, held


def _residuals(errors):
    if len(errors) == 1:
        return {"oxide_top":errors[0],"nitride_top":errors[0],"nitride_thickness":np.zeros_like(errors[0])}
    return {"oxide_top":errors[0],"nitride_thickness":errors[1],"nitride_top":errors[0]+errors[1]}


def fit_films(field, holdout=None):
    """Return editable parameters, bounded Fourier expansions, and independent holdout errors.

    An optional boolean Y-row mask selects the held-out rows. The delivered model
    is fitted on the whole sample. A second fit excludes the held-out rows to
    measure spatial generalization within the same sample.
    """
    x0, y0 = map(float, field.origin[:2])
    x1, y1 = map(float, field.upper[:2])
    bounds = [x0, x1, y0, y1]
    materials = {m["name"] for m in field.meta["materials"]}
    present = materials & {OXIDE, NITRIDE}
    layers = len(present)
    params = dict(present=bool(present), layer_count=layers, bounds_um=bounds)
    if not present:
        return params, {}, dict(present=False)
    if OXIDE not in present:
        raise UnsupportedFilmTopology("The compact parameter model supports oxide-only or oxide followed by nitride")

    x, y, oxide, top, audit = native_heights(field,layers)
    values_nm = [1000*oxide]
    if layers==2:
        values_nm.append(1000*(top-oxide))
    unit_y = (y - y0) / (y1 - y0)
    held_out = (
        ((.12 <= unit_y) & (unit_y < .19)) | ((.65 <= unit_y) & (unit_y < .72))
        if holdout is None else np.asarray(holdout)
    )
    if held_out.shape != (len(y),) or held_out.dtype != bool or not held_out.any():
        raise ValueError("Film holdout must be a non-empty boolean mask of the Y rows")
    candidates=[]
    orders=(0,) if all(np.ptp(h) < 1e-9 for h in values_nm) else (1,2,3,4)
    accepted=False
    for order in orders:
        bx,by=_basis(x,x0,x1,order),_basis(y,y0,y1,order)
        result=_fit_fields(values_nm,(bx,by),held_out)
        if result is None:
            break
        fit,holdout_residuals=result
        coeff={key:matrix.ravel()[1:].copy() for key,matrix in zip(FILM_COEFFICIENTS,fit)}
        params.update(oxide_top_nm=float(fit[0][0,0]),oxide_variation_scale=1.,
                      fourier_orders_xy=[order,order])
        if layers==2:
            params.update(nitride_thickness_nm=float(fit[1][0,0]),nitride_variation_scale=1.)
        stats={k:_statistics(v) for k,v in _residuals(holdout_residuals).items()}
        candidate=dict(order_xy=[order,order],worst_heldout_rms_nm=max(q["rms_nm"] for q in stats.values()))
        candidates.append(candidate)
        if candidate["worst_heldout_rms_nm"]>MAX_COMPACT_RMS_NM:
            continue
        try:
            model=Film(params,coeff)
            model.validate(silicon_top_um=audit["silicon_occupied_top_cell_upper_um"])
        except ValueError as exc:
            candidate["physical_bounds_failure"]=str(exc)
            continue
        oxide_fit,top_fit=model.heights(x[None,:],y[:,None])
        full_stats={name:_statistics(delta) for name,delta in (
            ("oxide_top",1000*(oxide_fit-oxide)),
            ("nitride_thickness",1000*((top_fit-oxide_fit)-(top-oxide))),
            ("nitride_top",1000*(top_fit-top)))}
        candidate["worst_full_grid_rms_nm"]=max(q["rms_nm"] for q in full_stats.values())
        if candidate["worst_full_grid_rms_nm"]<=MAX_COMPACT_RMS_NM:
            accepted=True
            break
    audit.update(fourier_candidate_orders=candidates,compact_rms_limit_nm=MAX_COMPACT_RMS_NM)
    if not accepted:
        raise UnsupportedFilmTopology(
            f"No eligible bounded Fourier cap passed the measured {MAX_COMPACT_RMS_NM:g} nm height RMS criterion",
            audit)
    thickness=top-oxide
    native_summary = {
        name: dict(min_nm=float(1000 * h.min()), max_nm=float(1000 * h.max()),
                   mean_nm=float(1000 * np.mean(h)), rms_about_mean_nm=float(1000 * np.std(h)))
        for name, h in (("oxide_top", oxide), ("nitride_thickness", thickness), ("nitride_top", top))
    }
    audit.update(
        present=True, basis="tensor product of bounded periodic Fourier terms in wafer X and Y",
        fitted_coefficient_count=int(sum(v.size for v in coeff.values())), editable_mean_count=layers,
        held_out_y_rows=int(held_out.sum()),
        held_out_y_centers_um=y[held_out].tolist(),
        native=native_summary,
        all_grid_fit=full_stats,
        independent_y_holdout=stats,
        film_only_voxel_fraction_errors=_column_occupancy_errors(
            (oxide, top), (oxide_fit, top_fit), field.pitch, float(field.origin[2])),
        film_voxel_error_method="XY cell-center heights and exact vertical filled fractions, with native silicon held fixed",
    )
    return params, coeff, audit
