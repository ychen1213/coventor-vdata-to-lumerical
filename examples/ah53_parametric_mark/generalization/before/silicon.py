"""Fit finite etched silicon stripes and their common trench floor in wafer coordinates."""

import math

import numpy as np
import shapely
from scipy.fft import dctn, idctn
from scipy.interpolate import BSpline, PchipInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter
from shapely.geometry import Polygon, box

from sections import mask


LONG_POINTS = 513
END_POINTS = 65
HEIGHT_POINTS = 65
FLOOR_POINTS = (141, 129)
# Samples in these contiguous bands are held back before any fit or transform.
HOLDOUT = ((-7.35, -7.15), (1.25, 1.45), (6.05, 6.25))
EPS = 1e-10


def crossing(values, axis, origin, reverse=False):
    """First 50% crossing reached when walking away from an interior point."""
    candidates = axis >= origin if reverse else axis <= origin
    x = axis[candidates][::-1] if reverse else axis[candidates]
    f = values[..., candidates]
    if reverse:
        f = f[..., ::-1]
    inside = f > 64
    j = inside.shape[-1] - np.argmax(~inside[..., ::-1], axis=-1)
    valid = inside[..., -1] & np.any(~inside, axis=-1)
    j = np.clip(j, 1, len(x)-1)
    a = np.take_along_axis(f, (j-1)[..., None], axis=-1)[..., 0]
    b = np.take_along_axis(f, j[..., None], axis=-1)[..., 0]
    t = np.divide(64-a, b-a, out=np.zeros_like(a, dtype=float), where=a != b)
    return np.where(valid, x[j-1]+t*(x[j]-x[j-1]), np.nan)


def interpolate(out_axis, source_axis, values, allowed):
    k = np.isfinite(values) & allowed
    if np.count_nonzero(k) < 5:
        return np.full_like(out_axis, np.nan)
    return np.interp(out_axis, source_axis[k], values[k])


def axial_samples(field, x, y, z, centers, y0, half_length, width):
    """Obtain directed contours, choosing the component attached to each stripe centre."""
    u = np.linspace(-1., 1., LONG_POINTS)
    v = np.linspace(-1., 1., END_POINTS)
    long = np.full((len(centers), 2, len(z), len(u)), np.nan)
    end = np.full((len(centers), 2, len(z), len(v)), np.nan)
    keep_y = np.logical_and.reduce([(y-y0 < a) | (y-y0 > b) for a, b in HOLDOUT])
    y_region = np.abs(y-y0) <= half_length+0.5
    for i, height in enumerate(z):
        f = field.sample(height)[..., 0]
        for b, center in enumerate(centers):
            window = abs(x-center) < 0.64*width
            fside = f[:, window]
            left, right = [crossing(fside, x[window], center, rev) for rev in (False, True)]
            for side, trace in enumerate((left, right)):
                long[b, side, i] = interpolate(y0+half_length*u, y, trace, keep_y & y_region)
            coords = np.array([np.nanmedian(trace[keep_y & (abs(y-y0) < 0.7*half_length)])
                               if np.isfinite(trace[keep_y & (abs(y-y0) < 0.7*half_length)]).any() else np.nan
                               for trace in (left, right)])
            if not np.isfinite(coords).all():
                continue
            # Stop short of the corners. Adjacent long sides supply the missing corner positions.
            end_x = coords.mean() + 0.49*(coords[1]-coords[0])*v
            ran = (abs(x-center) < 0.65*width)
            cap = f[y_region][:, ran].T
            for side, rev in enumerate((False, True)):
                edge = crossing(cap, y[y_region], y0, rev)
                end[b, side, i] = interpolate(end_x, x[ran], edge, abs(x[ran]-coords.mean()) < 0.49*(coords[1]-coords[0]))
    for curves in (long, end):
        for bar in curves:
            for side in bar:
                good = np.isfinite(side).all(axis=1)
                if np.count_nonzero(good) < 4:
                    raise ValueError("Expected a finite stripe with identifiable connected edges above the groove floor")
                side[:] = PchipInterpolator(z[good], side[good], axis=0, extrapolate=False)(np.clip(z,z[good].min(),z[good].max()))
    return long, end


def floor_samples(field, x, y, lower_um, y0, min_cap_um):
    """Use the same interpolated 50% interface as the native optical reconstruction."""
    lo = int(round((lower_um-field.origin[2])/field.pitch))
    hi = min(field.shape[2], int(round((min_cap_um-field.origin[2])/field.pitch))+1)
    prev = field.ds[lo, :, :, 0].astype(np.int16)
    height = np.zeros((len(y),len(x)),dtype=np.float32)+min_cap_um+.005
    for i in range(lo+1,hi):
        cur=field.ds[i, :, :, 0].astype(np.int16)
        index=(prev>64)&(cur<=64)
        height[index]=field.origin[2]+(i-.5+(prev[index]-64)/(prev[index]-cur[index]))*field.pitch
        prev=cur
    # A rib footprint can be larger near the shallow troughs. Mask only columns
    # whose equivalent height already indicates that the elevated rib owns them.
    invalid = height > min_cap_um
    keep_y = np.logical_and.reduce([(y-y0 < a) | (y-y0 > b) for a, b in HOLDOUT])
    if np.count_nonzero(~invalid) < invalid.size*0.4:
        raise ValueError("The reference must expose a continuous groove and exterior floor")
    # Fill the three holdout bands by interpolation exclusively from training rows.
    for j in np.where(~keep_y)[0]:
        k = np.searchsorted(y[keep_y],y[j])
        a,b = np.flatnonzero(keep_y)[[k-1,k]]
        t=(y[j]-y[a])/(y[b]-y[a])
        height[j] = (1-t)*height[a]+t*height[b]
        invalid[j] = invalid[a]|invalid[b]
    yf = np.linspace(y[0], y[-1], FLOOR_POINTS[0])
    xf = np.linspace(x[0], x[-1], FLOOR_POINTS[1])
    yi = np.clip(np.searchsorted(y,yf),0,len(y)-1)
    xi = np.clip(np.searchsorted(x,xf),0,len(x)-1)
    valid = ~invalid[np.ix_(yi,xi)]
    values = height[np.ix_(yi,xi)]
    # Extrapolate the floor beneath masked ribs from their closest measured terrain.
    nearest = distance_transform_edt(~valid,sampling=(yf[1]-yf[0],xf[1]-xf[0]),
                                     return_distances=False,return_indices=True)
    estimate = values[tuple(nearest)]
    filled = np.where(valid,values,gaussian_filter(estimate,1.0))
    return xf, yf, filled, height, invalid


def knots(points, n, special):
    low, high = points[0], points[-1]
    samples = np.sort(np.r_[np.linspace(low,high,200),special])
    interior=np.quantile(samples,np.linspace(0.,1.,n-2)[1:-1])
    return np.r_[[low]*4,interior,[high]*4]


def fit_floor(x, y, height, invalid, centers, width, length, center_y):
    # Treat the shoulder's gradual, low fraction changes as data. The core rib
    # belongs to the sidewall representation and is protected in this fit.
    ny,nx=height.shape
    xi=np.arange(0,nx,7); yi=np.arange(0,ny,9)
    X,Y=x[xi],y[yi]
    obs=height[np.ix_(yi,xi)]
    good=(~invalid[np.ix_(yi,xi)])&(obs<.254)
    side=np.r_[centers-width/2,centers+width/2]
    xs=np.ravel(side[:,None]+np.linspace(-.46,.46,24))
    ys=np.ravel(center_y+np.array([-length/2,length/2])[:,None]+np.linspace(-1.25,1.25,60))
    result={}
    # Tensor-product spline orders use within the same scalar budgets as
    # the previous dense-grid spectral stages. Each stage can be read alone.
    for budget,(cx,cy) in ((0,(6,4)),(64,(8,6)),(256,(15,9)),(512,(21,12))):
        kx,ky=knots(x,cx,xs),knots(y,cy,ys)
        ax=BSpline.design_matrix(X,kx,3).toarray()
        ay=BSpline.design_matrix(Y,ky,3).toarray()
        iy,ix=np.nonzero(good)
        A=(ay[iy,:,None]*ax[ix,None,:]).reshape(len(ix),-1)
        # Anchor the few entirely hidden control regions to a smooth 220 nm
        # prior. A small curvature penalty suppresses near-singular extrapolation.
        median=float(np.median(obs[good]))
        ata=A.T@A
        f=A.T@(obs[good]-median)
        nx_c,ny_c=ax.shape[1],ay.shape[1]
        dx=np.kron(np.eye(ny_c),np.diff(np.eye(nx_c),2,axis=0))
        dy=np.kron(np.diff(np.eye(ny_c),2,axis=0),np.eye(nx_c))
        smooth=0.065*(dx.T@dx+dy.T@dy)
        value=np.linalg.solve(ata+smooth+np.eye(len(f))*.005,f).reshape(ny_c,nx_c)+median
        result.update({f"si_floor_b{budget}_xknots":kx,f"si_floor_b{budget}_yknots":ky,
                       f"si_floor_b{budget}_values":value})
    return result


def select_modes(values, limit, fixed=None):
    transform = dctn(values,axes=(-2,-1),norm="ortho")
    if fixed is not None:
        transform[..., :fixed[0], :fixed[1]] = 0.
    take = np.argsort(-np.abs(transform).ravel(),kind="stable")[:limit]
    indices = np.column_stack(np.unravel_index(take,transform.shape))
    return indices.astype(np.int32), transform.ravel()[take]


def unroll(shape, index, value):
    a = np.zeros(shape,dtype=float)
    if len(index):
        a[tuple(index.T)] = value
    return idctn(a,axes=(-2,-1),norm="ortho")


def counts(budget):
    # Floor is spread over a large area. The long sides contribute more surface
    # area than the end caps, which still retain their own independent modes.
    a, b = round(budget*0.45), round(budget*0.45)
    return (a,b,budget-a-b)


def detrend(traces, coord):
    x=coord-coord.mean()
    return traces - traces.mean(axis=-1,keepdims=True) - np.sum(traces*x,axis=-1,keepdims=True)/np.sum(x*x)*x


def vertical_split(residual, zgrid, z_switch, limit):
    """Keep shallow and upper sidewall modes in different smooth support windows."""
    split=np.argmin(abs(zgrid-z_switch))
    result={}
    for name,data,n in (("foot",residual[:,:,:split+1],int(round(limit*.6))),
                        ("wall",residual[:,:,split:],limit-int(round(limit*.6)))):
        idx,value=select_modes(data,n)
        result.update({f"si_{name}_index":idx,f"si_{name}_value":value})
    result["si_z_split"]=np.array(split,dtype=int)
    return result


def fit_silicon(field, nominal):
    lower, upper = np.asarray(field.origin), np.asarray(field.upper)
    x = lower[0]+(np.arange(field.shape[0])+.5)*field.pitch
    y = lower[1]+(np.arange(field.shape[1])+.5)*field.pitch
    centers = np.asarray(nominal["bar_centers_x_um"],dtype=float)
    y0 = float(nominal["center_y_um"])
    top = float(nominal["top_nm"])/1000
    depth = float(nominal["depth_nm"])/1000
    width = float(nominal["line_width_nm"])/1000
    length = float(nominal["length_nm"])/1000
    pitch = float(nominal["pitch_nm"])/1000
    if len(centers) != nominal["bar_count"] or width<=0 or length<=0 or depth<=0 or width>=pitch:
        raise ValueError("Expected specified finite, disjoint silicon stripes")
    floor_base = top-depth
    sampled = floor_base + depth*np.array([.075,.11,.14,.16,.18,.20,.22,.25,.28,.31,.35,.40,.48,.56,.64,.72,.80,.89,.95,.98,.998])
    raw_long, raw_end = axial_samples(field,x,y,sampled,centers,y0,length/2,width)
    height = np.linspace(sampled[0],sampled[-1],HEIGHT_POINTS)
    long = PchipInterpolator(sampled,raw_long,axis=2)(height)
    end = PchipInterpolator(sampled,raw_end,axis=2)(height)
    # Smooth common vertical profile plus one constant placement per stripe.
    # The residual modes retain low-frequency flare and high-frequency roughness.
    profile_z = sampled
    stripe_z = sampled[[0,2,4,6,8,11,14,17,20]]
    core_l = slice(LONG_POINTS//8,-LONG_POINTS//8)
    core_e = slice(END_POINTS//5,-END_POINTS//5)
    mean_long = long[...,core_l].mean(axis=-1)
    mean_end = end[...,core_e].mean(axis=-1)
    def baseline(a,reference):
        relative = a-reference[:,None,None]
        common = np.mean(relative,axis=0)
        offset = PchipInterpolator(height,relative-common,axis=2)(stripe_z)
        refined = PchipInterpolator(stripe_z,offset,axis=2)(height)
        controls = PchipInterpolator(height,common,axis=1)(profile_z)
        p = PchipInterpolator(profile_z,controls,axis=1)(height)
        return controls, offset, p[None,:,:,None]+refined[:,:,:,None]+reference[:,None,None,None]
    lprof,loff,bl = baseline(mean_long,centers)
    eprof,eoff,be = baseline(mean_end,np.full(len(centers),y0))
    long_residual = long-bl
    end_residual = end-be
    floor_min = max(lower[2],floor_base-.025)
    xf,yf,floor,native_floor,invalid = floor_samples(field,x,y,floor_min,y0,sampled[6])
    floor_mid = float(np.median(floor))
    floor_spline=fit_floor(x,y,native_floor,invalid,centers,width,length,y0)
    a,b,c = counts(512)
    split = vertical_split(long_residual,height,floor_base+depth*.36,b)
    e_index,e_value = select_modes(end_residual,c)
    across = np.linspace(-length/2,length/2,LONG_POINTS)
    met = abs(across) <= .45*length
    resid = detrend(long[...,met],across[met])
    sig = np.sqrt(np.mean(resid**2,axis=-1))
    # Micrometre-scale sidewall bowing is distinct from the shorter LER bands.
    broad = gaussian_filter(long_residual,sigma=(0,0,.9,5.))
    high = long_residual-broad
    rz = np.argmin(abs(height-(top-.01)))
    sample = high[:,:,rz,met].reshape(-1,met.sum())
    rho = np.mean([np.corrcoef(sample[i],sample[i+1])[0,1] for i in range(0,len(sample),2)])
    rms = np.sqrt(np.mean(sample**2))
    spectra = np.fft.rfft(sample,axis=1)
    ac = np.fft.irfft(np.mean(abs(spectra)**2,axis=0),n=met.sum())
    below = np.flatnonzero(ac<ac[0]/math.e)
    corr_nm = max(1.,(below[0] if len(below) else 1)*np.diff(across)[0]*1000.)
    base_width = np.mean(mean_long[:,1,rz]-mean_long[:,0,rz])*1000.
    base_length = np.mean(mean_end[:,1,rz]-mean_end[:,0,rz])*1000.
    slope = (lprof[:,-2]-lprof[:,12])/(profile_z[-2]-profile_z[12])
    angles=np.degrees(np.arctan2(1.,abs(slope)))
    params = dict(bounds_um=[float(lower[0]),float(upper[0]),float(lower[1]),float(upper[1])],
                  bottom_solid_um=float(lower[2]),bar_count=len(centers),center_x_um=float(np.mean(centers)),center_y_um=y0,
                  line_width_nm=float(base_width),length_nm=float(base_length),pitch_nm=1000*pitch,top_nm=1000*top,depth_nm=1000*depth,
                  sidewall_angle_left_deg=float(angles[0]),sidewall_angle_right_deg=float(angles[1]),
                  corner_top_nm=0.,corner_bottom_nm=0.,bow_nm=0.,floor_scale=1.,
                  ler=dict(mode="replay",scale=1.,rms_nm=float(rms*1000),correlation_length_nm=float(corr_nm),
                           opposite_edge_correlation=float(np.nan_to_num(rho)),depth_correlation_length_nm=35.,seed=12345))
    centers_ideal = np.mean(centers)+pitch*(np.arange(len(centers))-(len(centers)-1)/2)
    coeff = dict(si_floor_x=xf,si_floor_y=yf,si_native_pitch=np.array(field.pitch),si_floor_mid=np.array(floor_mid),
                 **floor_spline,
                 si_end_index=e_index,si_end_value=e_value,**split,
                 si_center_offset=centers-centers_ideal,si_height=height,si_profile_z=profile_z,si_long_profile=lprof,
                 si_end_profile=eprof,si_long_offset=loff,si_end_offset=eoff,si_stripe_z=stripe_z,si_profiles_half_length=np.array(length/2),
                 si_reference=np.array([base_width,base_length,1000*top,1000*depth,*angles],dtype=float))
    audit=dict(source_pitch_nm=field.pitch*1000,fit_height_nodes_nm=(sampled*1000).tolist(),
               holdout_y_um=[[float(y0+a),float(y0+b)] for a,b in HOLDOUT],
               valid_floor_columns=int(np.count_nonzero(~invalid)),
               floor_equivalent_height_nm=[float(native_floor[~invalid].min()*1000),float(native_floor[~invalid].max()*1000)],
               fitted_near_top_line_width_nm=float(base_width),fitted_near_top_length_nm=float(base_length),
               measured_ler_near_top_nm=(sig[:,:,rz]*1000).tolist(),
               baseline_fitted_scalars=int(lprof.size+loff.size+eprof.size+eoff.size+24+len(centers)+1),
               editable_numeric_key_count=14,editable_roughness_numeric_key_count=6,
               non_amplitude_coordinate_arrays=["sampling axes", "spline knots", "vertical interpolation nodes", "integer mode indices"],
               modal_budget_partition={str(n):dict(floor=floor_values-24,long_edges=counts(n)[1],end_caps=counts(n)[2])
                                       for n,floor_values in ((0,24),(64,48),(256,135),(512,252))})
    return params, coeff, audit


class Silicon:
    """Continuous stripe widths, finite ends and a shared substrate floor."""

    def __init__(self,params,coeff,budget):
        if int(budget)!=budget or not 0<=budget<=512:
            raise ValueError("Expected an integer residual budget between 0 and 512")
        self.params=params
        self.bounds=np.asarray(params["bounds_um"],dtype=float)
        self.cell=box(*self.bounds[[0,2,1,3]])
        self.top_um=params["top_nm"]/1000
        self.bottom_um=params["bottom_solid_um"]
        self.depth_um=params["depth_nm"]/1000
        self.width=params["line_width_nm"]/1000
        self.length=params["length_nm"]/1000
        self.pitch=params["pitch_nm"]/1000
        self.y0=params["center_y_um"]
        bars=int(params["bar_count"])
        if (bars!=params["bar_count"] or bars<1 or min(self.length,self.width,self.pitch,self.depth_um)<=0 or self.width>=self.pitch
                or not 0<=params["floor_scale"] or not 0<params["sidewall_angle_left_deg"]<=90
                or not 0<params["sidewall_angle_right_deg"]<=90
                or min(params["corner_top_nm"],params["corner_bottom_nm"])<0
                or self.top_um-self.depth_um<=self.bottom_um):
            raise ValueError("Invalid stripe count, dimensions, angle or roughness/floor setting")
        self.ler=params["ler"]
        if self.ler["mode"] not in ("random","replay") or min(self.ler["scale"],self.ler["rms_nm"])<0:
            raise ValueError("Expected a nonnegative roughness and replay or random mode")
        ref_count = len(coeff["si_center_offset"])
        # Additional or removed stripes reuse the nearest fitted profiles about the
        # centre, without storing any source voxels in the generated model.
        pattern=np.clip(np.floor(np.arange(bars)+(ref_count-bars)/2).astype(int),0,ref_count-1)
        self.centers=params["center_x_um"]+self.pitch*(np.arange(bars)-(bars-1)/2)+coeff["si_center_offset"][pattern]
        if (self.centers[0]-self.width/2<=self.bounds[0] or self.centers[-1]+self.width/2>=self.bounds[1]
                or self.y0-self.length/2<=self.bounds[2] or self.y0+self.length/2>=self.bounds[3]):
            raise ValueError("The requested mark touches the RCWA cell edge")
        self.orig_width,self.orig_length,self.orig_top,self.orig_depth,*self.orig_angles = coeff["si_reference"]
        self.z_src=coeff["si_height"]
        self.ref_y_len = float(coeff["si_profiles_half_length"])*2.
        self.floor_mid=float(coeff["si_floor_mid"])
        af,al,ae=counts(int(budget))
        regularize_wall = params.get("upper_wall_regularization", False)
        if regularize_wall:
            if budget!=512 or "si_upper_wall_scale" not in coeff:
                raise ValueError("The calibrated upper-wall correction requires the 512-coefficient budget")
            ae-=len(coeff["si_upper_wall_scale"])
        def load(tag,limit,shape):
            return unroll(shape,coeff[f"si_{tag}_index"][:limit],coeff[f"si_{tag}_value"][:limit])
        fx,fy=coeff["si_floor_x"],coeff["si_floor_y"]
        if "si_floor_b0_values" in coeff:
            key=f"si_floor_b{max(p for p in (0,64,256,512) if p<=budget)}"
            ax=BSpline.design_matrix(fx,coeff[key+"_xknots"],3).toarray()
            ay=BSpline.design_matrix(fy,coeff[key+"_yknots"],3).toarray()
            hfloor=np.clip(ay@coeff[key+"_values"]@ax.T,.19,.255)-self.floor_mid
        else:
            base=unroll((len(fy),len(fx)),coeff["si_floor_base_index"],coeff["si_floor_base_value"])
            hfloor=base+load("floor",af,base.shape)
        z_shift=(self.top_um-self.depth_um)-(self.orig_top-self.orig_depth)/1000.
        self.floor_heights = self.floor_mid+z_shift+params["floor_scale"]*hfloor
        # Keep a parametric floor independent of the sidewall resampling and
        # contour precisely on its physical grid only where the floor is exposed.
        self.floor_min=float(self.floor_heights.min())
        self.floor_max=float(self.floor_heights.max())
        self.floor_x=np.r_[self.bounds[0],fx,self.bounds[1]]
        self.floor_y=np.r_[self.bounds[2],fy,self.bounds[3]]
        if "si_z_split" in coeff:
            split = int(coeff["si_z_split"])
            nfoot=int(round(al*.6))
            foot=load("foot",nfoot,(ref_count,2,split+1,LONG_POINTS))[pattern]
            wall=load("wall",al-nfoot,(ref_count,2,HEIGHT_POINTS-split,LONG_POINTS))[pattern]
            joining=(foot[:,:,-1:]+wall[:,:,:1])/2.
            foot[:,:,-1:]=joining; wall[:,:,:1]=joining
            l = np.concatenate((foot[:,:,:-1],wall),axis=2)
        else:
            l = load("long",al,(ref_count,2,HEIGHT_POINTS,LONG_POINTS))[pattern]
        e = load("end",ae,(ref_count,2,HEIGHT_POINTS,END_POINTS))[pattern]
        if params.get("cap_regularization", False):
            # Shallow-floor mergers can put large variations into finite end
            # traces. Prevent their compressed vertical modes from ringing into
            # near-vertical upper end caps; retain the measured mean end itself.
            base_z = (self.orig_top-self.orig_depth)/1000.
            norm = (self.z_src-base_z)/(self.orig_depth/1000.)
            t=np.clip((norm-4/15)/(1/6),0.,1.)
            e *= (1-t**2*(3-2*t))[None,None,:,None]
        if regularize_wall:
            u=np.linspace(-1.,1.,LONG_POINTS)
            met=abs(u)<.90
            window=l[...,met]
            trend=window.mean(axis=-1,keepdims=True)+np.sum(window*u[met],axis=-1,keepdims=True)/np.dot(u[met],u[met])*u
            h=coeff["si_upper_wall_calibration_z"]
            scale=PchipInterpolator(h,coeff["si_upper_wall_scale"])(np.clip(self.z_src,h.min(),h.max()))
            t=np.clip((self.z_src-.30)/.042,0.,1.)
            smooth_depth=t*t*(3-2*t)
            t=np.clip((.998-abs(u))/.06,0.,1.)
            smooth_end=t*t*(3-2*t)
            l -= (l-trend)*(smooth_depth*(1-scale))[None,None,:,None]*smooth_end[None,None,None,:]
        # Longitudinal shape terms below a wavelength of 1 µm are the replayable
        # short-scale variation. Removing LER leaves the shoulders and low modes.
        smoothed=gaussian_filter(l,sigma=(0,0,.9,5.))
        short=l-smoothed
        if self.ler["mode"]=="replay":
            l=smoothed+self.ler["scale"]*short
        else:
            l=smoothed+self.random_roughness(l.shape)
        pz=coeff["si_profile_z"]
        lbase = PchipInterpolator(pz,coeff["si_long_profile"],axis=1)(self.z_src)[None,:,:,None]
        ebase = PchipInterpolator(pz,coeff["si_end_profile"],axis=1)(self.z_src)[None,:,:,None]
        def offsets(tag):
            values=coeff[f"si_{tag}_offset"][pattern]
            if "si_stripe_z" in coeff:
                return PchipInterpolator(coeff["si_stripe_z"],values,axis=2)(self.z_src)[...,None]
            return values[:,:,None,None]
        l += lbase+offsets("long")
        e += ebase+offsets("end")
        sign = np.array([-1.,1.])[None,:,None,None]
        l += sign*(params["line_width_nm"]-self.orig_width)*.0005
        e += sign*(params["length_nm"]-self.orig_length)*.0005
        self.long=PchipInterpolator(self.z_src,l,axis=2,extrapolate=False)
        self.end=PchipInterpolator(self.z_src,e,axis=2,extrapolate=False)
        self.y_fraction=np.linspace(0.,1.,LONG_POINTS)
        self.x_fraction=np.linspace(0.,1.,END_POINTS)

    def random_roughness(self,shape):
        l=self.ler
        if l["correlation_length_nm"]<=0 or l["depth_correlation_length_nm"]<=0:
            raise ValueError("Random LER needs positive correlation lengths")
        rng=np.random.default_rng(l["seed"])
        raw=rng.standard_normal(shape)
        rho=float(l["opposite_edge_correlation"])
        if not -1<=rho<=1:
            raise ValueError("Expected a correlation coefficient from −1 to 1")
        raw[:,1]=rho*raw[:,0]+np.sqrt(max(0.,1-rho*rho))*raw[:,1]
        sigma_y=l["correlation_length_nm"]/(2.*self.length*1000/(shape[-1]-1))
        sigma_z=l["depth_correlation_length_nm"]/(2.*self.depth_um*1000/(shape[-2]-1))
        raw=gaussian_filter(raw,sigma=(0,0,sigma_z,sigma_y),mode="reflect")
        raw=detrend(raw,np.linspace(-1.,1.,shape[-1]))
        rms=np.sqrt(np.mean(raw**2,axis=-1,keepdims=True))
        return np.divide(raw,rms,out=np.zeros_like(raw),where=rms>1e-15)*l["rms_nm"]*l["scale"]/1000.

    def stripes(self,z):
        k=self.orig_top/1000-(self.top_um-z)*self.orig_depth/1000/self.depth_um
        k=np.clip(k,self.z_src[0],self.z_src[-1])
        xs=self.long(k)+self.centers[:,None,None]
        ys=self.end(k)+self.y0
        u=np.clip((self.top_um-z)/self.depth_um,0.,1.)
        sign=np.array([-1.,1.])
        slopes=1/np.tan(np.radians([self.params["sidewall_angle_left_deg"],self.params["sidewall_angle_right_deg"]]))
        base=1/np.tan(np.radians(self.orig_angles))
        offset=(slopes-base)*u*self.depth_um
        # Positive top rounding retracts the top edge. Positive bottom rounding
        # and bowing expand the middle or lower edge symmetrically.
        rt=self.params["corner_top_nm"]/1000
        rb=self.params["corner_bottom_nm"]/1000
        rounding=(rb*(1-np.sqrt(1-np.clip(1-(z-(self.top_um-self.depth_um))/max(rb,EPS),0.,1.)**2))
                  -rt*(1-np.sqrt(1-np.clip(1-(self.top_um-z)/max(rt,EPS),0.,1.)**2)))
        offset+=rounding+self.params["bow_nm"]/1000*4*u*(1-u)
        result=[]
        for lr,end in zip(xs+sign[None,:,None]*offset[None,:,None],ys):
            low,high = end
            left,right = lr
            if np.any(right<=left) or np.any(high<=low):
                raise ValueError("Fitted stripe cross-section folded under these parameters")
            # Join each side to its own cap endpoints, allowing finite width-dependent ends.
            side_y1=low[0]+(high[0]-low[0])*self.y_fraction
            side_y2=low[-1]+(high[-1]-low[-1])*self.y_fraction
            cap_x1=left[0]+(right[0]-left[0])*self.x_fraction
            cap_x2=left[-1]+(right[-1]-left[-1])*self.x_fraction
            outline=np.concatenate([np.c_[cap_x1,low],np.c_[right,side_y2][1:],
                                    np.c_[cap_x2,high][-2::-1], np.c_[left,side_y1][-2:0:-1]])
            poly=Polygon(outline)
            if not poly.is_valid:
                raise ValueError(f"Self-intersecting stripe at Z={z*1000:.3f} nm")
            result.append(poly)
        return result

    def section(self,z_um):
        if z_um>=self.top_um or z_um<self.bottom_um:
            return Polygon()
        if z_um<self.floor_min:
            return self.cell
        floor=mask(self.floor_heights,z_um,self.floor_x,self.floor_y,self.cell)
        bars=self.stripes(z_um)
        merged=shapely.union_all(bars)
        if abs(merged.area-sum(p.area for p in bars))>1e-9 or not self.cell.covers(merged):
            raise ValueError(f"Stripe overlap or out-of-cell part at Z={z_um*1000:.3f} nm")
        return merged.union(floor)
