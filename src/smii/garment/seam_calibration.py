"""Measured line coefficients for the original stitch and seam heat operators.

Line stiffness [N/m²] times tributary seam length [m] gives nodal spring
stiffness [N/m]. Line conductance [W/(m K)] times length gives W/K.
No stitch failure, hysteresis, or anisotropic seam law is inferred.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class SeamCoupon:
    specimen_id: str
    evidence_id: str
    length_m: float
    gap_m: float
    force_n: float
    force_error_n: float
    delta_temperature_k: float
    heat_w: float
    heat_error_w: float


def _fit(rows,holdout,axis):
    lo,hi=0.,np.inf
    def channels(r):
        return ((r.length_m*r.gap_m,r.force_n,r.force_error_n) if axis=="mechanical"
                else (r.length_m*r.delta_temperature_k,r.heat_w,r.heat_error_w))
    for r in rows:
        a,y,e=channels(r)
        if a==0.:
            if abs(y)>e:
                raise ValueError("inconsistent zero-response seam channel")
            continue
        l,h=sorted(((y-e)/a,(y+e)/a))
        lo=max(lo,l); hi=min(hi,h)
    if not np.isfinite([lo,hi]).all() or lo<=0 or hi<lo:
        raise ValueError("unidentifiable or inconsistent seam interval")
    k=lo+(hi-lo)/2
    if not any(channels(r)[0]!=0. for r in holdout):
        raise ValueError("uninformative seam holdout")
    if any(abs(k*a-y)>e for a,y,e in map(channels,holdout)):
        raise ValueError("seam holdout residual exceeds error")
    return float(k),(float(lo),float(hi))


@dataclass(frozen=True)
class CalibratedSeamLine:
    stiffness_n_per_m2: float
    conductance_w_per_mk: float
    max_gap_m: float
    max_abs_delta_temperature_k: float
    evidence: dict

    def coefficients(self,domain,uv,assembly):
        lengths=seam_tributary_lengths(domain,uv,assembly)
        return self.stiffness_n_per_m2*lengths,self.conductance_w_per_mk*lengths

    def admits(self,xyz,temperature,pairs):
        gap=np.linalg.norm(xyz[pairs[:,1]]-xyz[pairs[:,0]],axis=1)
        dt=np.abs(temperature[pairs[:,1]]-temperature[pairs[:,0]])
        return bool(np.all(gap<=self.max_gap_m+1e-12) and
                    np.all(dt<=self.max_abs_delta_temperature_k+1e-10))


def calibrate_seam_line(training,holdout,*,material_lot,seam_process,scope):
    from dataclasses import asdict
    from hashlib import sha256
    import json
    a,b=tuple(training),tuple(holdout)
    if (not a or not b or not isinstance(material_lot,str) or not material_lot.strip()
            or not isinstance(seam_process,str) or not seam_process.strip()
            or scope not in ("synthetic","measured_coupon")
            or {r.specimen_id for r in a}&{r.specimen_id for r in b}
            or len({r.evidence_id for r in a+b})!=len(a+b)):
        raise ValueError("explicit independent seam coupon evidence required")
    for r in a+b:
        if (not r.specimen_id or not r.evidence_id or not np.isfinite(
                [r.length_m,r.gap_m,r.force_n,r.force_error_n,r.delta_temperature_k,r.heat_w,r.heat_error_w]).all()
                or r.length_m<=0 or r.gap_m<0 or min(r.force_error_n,r.heat_error_w)<=0):
            raise ValueError("invalid seam coupon")
    k,ki=_fit(a,b,"mechanical")
    h,hi=_fit(a,b,"thermal")
    gap=max(r.gap_m for r in a)
    dt=max(abs(r.delta_temperature_k) for r in a)
    # No extrapolation beyond maximum tested magnitude; zero rest force
    # and zero heat at zero temperature difference are model assumptions.
    if any(r.gap_m>gap or abs(r.delta_temperature_k)>dt for r in b):
        raise ValueError("seam holdout outside training envelope")
    def evidence(rows):
        return [{"specimen":r.specimen_id,"id":r.evidence_id,
                 "sha256":sha256(json.dumps(asdict(r),sort_keys=True,allow_nan=False).encode()).hexdigest()}
                for r in rows]
    return CalibratedSeamLine(k,h,gap,dt,{"scope":scope,"material_lot":material_lot,
        "seam_process":seam_process,"stiffness_n_per_m2":k,"stiffness_interval":ki,
        "conductance_w_per_mk":h,"conductance_interval":hi,"max_gap_m":gap,
        "max_abs_delta_temperature_k":dt,"training":evidence(a),"holdout":evidence(b),"promotion":0})


def seam_tributary_lengths(domain,uv,assembly):
    """Half of each paired mean rest edge length to each actual endpoint link."""
    if assembly["ideal_weld"]:
        raise ValueError("line law requires actual compliant seam incidence")
    maps=assembly["chart_to_assembly"]
    lengths={}
    for sides in domain.seam_pairs.values():
        (c,a,b,_),(d,e,f,_)=sides
        l=float(np.linalg.norm(uv[c][a]-uv[c][b]))
        r=float(np.linalg.norm(uv[d][e]-uv[d][f]))
        if not np.isfinite([l,r]).all() or min(l,r)<=0:
            raise ValueError("invalid paired rest seam length")
        for u,v in ((maps[c][a],maps[d][f]),(maps[c][b],maps[d][e])):
            if u!=v:
                pair=tuple(sorted((int(u),int(v))))
                lengths[pair]=lengths.get(pair,0.)+(l+r)/4
    pairs=[tuple(map(int,p)) for p in assembly["seam_node_pairs"]]
    if set(pairs)!=set(lengths):
        raise ValueError("seam length incidence mismatch")
    return np.array([lengths[p] for p in pairs],dtype=float)
