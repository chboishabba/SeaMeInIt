"""Conditional finite reflectance inverse; RGB is an observer, not a spectrum.

Rows are supplied calibrated linear detector/illumination operators on one
material address. No inference of lighting, camera response, or skin BRDF.
"""
import numpy as np
from scipy.optimize import linprog


def reflectance_rows(detector, illumination):
    """Diagonal elastic diffuse model, with incident irradiance / pi included.

    detector: channels x bins (including bin measure); illumination: views x
    bins (including known shading/exposure). Reflectance coefficients are [0,1].
    For non-diagonal transport, supply already-pulled rows to reflectance_bounds.
    """
    w, e = map(lambda x: np.asarray(x, dtype=float), (detector, illumination))
    if (w.ndim != 2 or e.ndim != 2 or not w.size or not e.size
            or w.shape[1] != e.shape[1] or not np.isfinite(w).all()
            or not np.isfinite(e).all() or np.any(w < 0) or np.any(e < 0)):
        raise ValueError('invalid calibrated diffuse operator')
    a = (e[:, None, :] * w[None, :, :]).reshape(-1, w.shape[1])
    if not np.isfinite(a).all():
        raise ValueError('nonfinite detector rows')
    return a


def reflectance_bounds(rows, lower, upper, targets):
    """Enclose target linear observers over 0<=rho<=1, lower<=A rho<=upper.

    LP proposes dual weights; recompute a valid box-support upper bound
    for any nonnegative dual, including imperfect dual stationarity.
    Ordinary float arithmetic, not a directed-rounding certificate.
    """
    A, lo, hi, T = map(lambda x: np.asarray(x, dtype=float), (rows, lower, upper, targets))
    if (A.ndim != 2 or not A.size or not 0 < A.shape[0] <= 4096
            or not 0 < A.shape[1] <= 1024 or lo.shape != (len(A),) or hi.shape != lo.shape
            or T.ndim != 2 or T.shape[1] != A.shape[1] or not 0 < len(T) <= 128
            or not all(np.isfinite(x).all() for x in (A, lo, hi, T)) or np.any(lo > hi)):
        raise ValueError('invalid reflectance domain')
    G, h = np.vstack((A, -A)), np.r_[hi, -lo]
    def solve(c):
        result = linprog(c, A_ub=G, b_ub=h, bounds=(0,1), method='highs')
        if not result.success:
            raise ValueError('reflectance inverse infeasible or unresolved')
        return result
    feasible = solve(np.zeros(A.shape[1]))
    def bound(t):
        sol = solve(-t)
        lam = np.maximum(0., -sol.ineqlin.marginals)
        residual = t-G.T@lam
        value = float(lam@h+np.maximum(residual,0.).sum())
        if not np.isfinite(value):
            raise ValueError('nonfinite reflectance bound')
        return min(value,float(np.maximum(t,0.).sum()))
    low = np.array([-bound(-t) for t in T]); high = np.array([bound(t) for t in T])
    if np.any(low>high):
        raise ValueError('inconsistent numerical target enclosure')
    return {'lower':low, 'upper':high, 'witness':feasible.x,
            'rank':int(np.linalg.matrix_rank(A)), 'target_width':np.maximum(0.,high-low),
            'scope':'conditional finite linear reflectance; no spectral or body authorization'}


def srgb8_linear_intervals(codes):
    """Ideal nearest-code sRGB preimages; reject end codes (possible clipping).

    Not a phone RAW decoder. Apply only to calibrated ideal sRGB, without
    unknown exposure, tone mapping, white balance or compression errors.
    """
    c=np.asarray(codes)
    if c.dtype.kind not in 'iu' or np.any(c<=0) or np.any(c>=255):
        raise ValueError('unresolved clipped or non-sRGB8 observation')
    def decode(s):
        return np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
    return decode((c-.5)/255.),decode((c+.5)/255.)


def photometric_normal(lights, intensity, error):
    """Calibrated one-channel Lambertian, unshadowed direct illumination.

    lights rows include known intensity/direction; intensity is linear,
    error per observation includes all admitted residuals. g=albedo*normal.
    No normal is resolved if the enclosing ball contains the origin.
    """
    L,y,e=map(lambda x:np.asarray(x,dtype=float),(lights,intensity,error))
    if (L.ndim!=2 or L.shape[1]!=3 or not 3<=len(L)<=4096 or y.shape!=(len(L),)
            or e.shape!=y.shape or not all(np.isfinite(x).all() for x in (L,y,e))
            or np.any(y<0) or np.any(e<=0)):
        raise ValueError('invalid photometric domain')
    A,b=L/e[:,None],y/e
    if not np.isfinite(A).all() or not np.isfinite(b).all():
        raise ValueError('nonfinite photometric system')
    U,s,Vt=np.linalg.svd(A,full_matrices=False)
    if s[-1]<=1e-10*s[0]:
        raise ValueError('unresolved lighting rank')
    g=Vt.T@((U.T@b)/s); radius=float(np.sqrt(len(L))/s[-1]); norm=float(np.linalg.norm(g))
    if not np.isfinite([radius,norm]).all() or norm<=radius:
        raise ValueError('unresolved normal direction')
    if np.any(np.abs(L@g-y)>e) or np.any(L@g<0) or norm>1:
        raise ValueError('photometric centre outside model')
    return {'normal':g/norm,'albedo_interval':np.array([norm-radius,min(1.,norm+radius)]),
            'angular_radius_rad':float(np.arcsin(radius/norm)), 'scaled_normal_radius':radius}


def addressed_reflectance(atlas, views, parts, uv, pixels, rows, lower, upper,
                          targets, *, pixel_tolerance, max_checks):
    """One material address, multiple calibrated detector observations.

    Visibility is checked on supplied mesh; samples and light-transport rows
    must be measured/calibrated externally. No inference of matching or BRDF.
    """
    from .addressed_capture import _same, _stencil
    views=tuple(views); m=len(views)
    p,u,x,A,lo,hi,tol=map(np.asarray,(parts,uv,pixels,rows,lower,upper,pixel_tolerance))
    if (not 1<=m<=64 or p.shape!=(m,) or p.dtype.kind not in 'iu' or u.shape!=(m,2)
            or x.shape!=(m,2) or A.ndim!=3 or A.shape[0]!=m or not A.shape[1]
            or lo.shape!=A.shape[:2] or hi.shape!=lo.shape or tol.shape!=(m,)
            or type(max_checks) is not int or max_checks<1):
        raise ValueError('invalid addressed photometric roster')
    if m*(len(atlas.faces)+max(len(g[0]) for g in atlas.groups.values()))>max_checks:
        raise ValueError('photometric visibility budget exceeded')
    addresses=[]
    for i,vis in enumerate(views):
        if len(vis.vertices)!=atlas.vertex_count or not np.array_equal(vis.faces,atlas.faces):
            raise ValueError('photometric carrier incidence mismatch')
        a=atlas.resolve(int(p[i]),u[i],max_checks=max_checks)
        vis.reopen(a,x[i],pixel_tolerance=tol[i],max_checks=max_checks)
        addresses.append(a)
    first=_stencil(atlas.faces[addresses[0].face_id],addresses[0].barycentric)
    if any(not _same(first,_stencil(atlas.faces[a.face_id],a.barycentric),0.) for a in addresses[1:]):
        raise ValueError('photometric material stencils differ; no appearance transport bound')
    out=reflectance_bounds(A.reshape(-1,A.shape[-1]),lo.ravel(),hi.ravel(),targets)
    out.update(face_id=addresses[0].face_id,barycentric=addresses[0].barycentric,
               atlas_carrier_id=atlas.carrier_id,promotion=0)
    return out
