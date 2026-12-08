"""Fit the existing Green-strain membrane law to measured coupon forces.

Prior art: Wang, Ramamoorthi and O'Brien, Data-Driven Elastic Models for
Cloth: Modeling and Measurement (2011), DOI 10.1145/1964921.1964966.
JMD/SMII: exact linear readback of this repository's force operator,
bounded parameter identification and independent specimen validation.
No inference from normalized seam penalties or clinical calibration.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
import json
import numpy as np
from scipy.spatial import ConvexHull,QhullError
from .joint_metric import MembraneLaw,metric_response


@dataclass(frozen=True)
class CouponObservation:
    specimen_id: str
    evidence_id: str
    uv_m: np.ndarray
    faces: np.ndarray
    xyz_m: np.ndarray
    # One generalized force per measured clamp/channel. A row of
    # dimensionless weights combines actual nodal external forces.
    force_channels: np.ndarray
    force_n: np.ndarray
    absolute_error_n: np.ndarray
    grain_angle_rad: float=0.


def coupon_digest(row):
    """Bind actual measured arrays and channel identity, not just names."""
    h=sha256(json.dumps([row.specimen_id,row.evidence_id,float(row.grain_angle_rad)],
                        ensure_ascii=False,allow_nan=False).encode())
    for name in ("uv_m","faces","xyz_m","force_channels","force_n","absolute_error_n"):
        a=np.ascontiguousarray(getattr(row,name),dtype="<i8" if name=="faces" else "<f8")
        h.update(name.encode())
        h.update(json.dumps(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _coupon(row,policy):
    uv=np.asarray(row.uv_m,dtype=float)
    faces=np.asarray(row.faces)
    x=np.asarray(row.xyz_m,dtype=float)
    W=np.asarray(row.force_channels,dtype=float)
    y=np.asarray(row.force_n,dtype=float)
    err=np.asarray(row.absolute_error_n,dtype=float)
    n=len(uv)
    if (not row.specimen_id or not row.evidence_id or uv.shape!=(n,2) or x.shape!=(n,3)
            or faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype.kind not in 'iu'
            or not len(faces) or faces.min()<0 or faces.max()>=n or set(faces.ravel())!=set(range(n))
            or W.ndim!=3 or W.shape[1:]!=(n,3) or not len(W)
            or y.shape!=(len(W),) or err.shape!=y.shape or np.any(err<=0)
            or np.any(np.linalg.norm(W.reshape(len(W),-1),axis=1)==0)
            or not all(np.isfinite(v).all() for v in (uv,x,W,y,err,row.grain_angle_rad))):
        raise ValueError("invalid measured coupon force domain")
    # Linear differences of positive-definite laws, so the original
    # constitutive response owns the regression columns and force sign.
    base=replace(policy,warp=1.,weft=1.,shear=1.,coupling=0.,grain_angle_rad=row.grain_angle_rad)
    def response(law):
        m=metric_response(uv,faces,x,law)
        if not m["admissible"]:
            raise ValueError("coupon outside declared material envelope")
        force=np.zeros_like(x)
        np.add.at(force,faces.ravel(),-m["internal_corner_force_n"].reshape(-1,3))
        return np.einsum("knj,nj->k",W,force),m
    b,m=response(base)
    columns=[]
    for name,step in (("warp",1.),("weft",1.),("shear",1.),("coupling",.5)):
        z,_=response(replace(base,**{name:getattr(base,name)+step}))
        columns.append((z-b)/step)
    strain=np.column_stack(((m["stretch"]**2-1)/2,
                            m["cosine"]*np.prod(m["stretch"],axis=1)))
    return np.column_stack(columns),y,err,strain


@dataclass(frozen=True)
class CalibratedMembrane:
    law: MembraneLaw
    coefficient_error_n_per_m: tuple
    strain_hull_equations: np.ndarray
    evidence: dict

    def law_for_chart(self,chart_id,chart,uv):
        return self.law

    def check_response(self,response):
        # Convex hull is a no-extrapolation guard in Green strain space,
        # NOT a claim of measured performance throughout that hull.
        stretch=np.asarray(response["stretch"],dtype=float)
        cosine=np.asarray(response["cosine"],dtype=float)
        if (stretch.ndim!=2 or stretch.shape[1]!=2 or cosine.shape!=(len(stretch),)
                or not np.isfinite(stretch).all() or not np.isfinite(cosine).all()):
            raise ValueError("invalid solved material response")
        e=np.column_stack(((stretch**2-1)/2,cosine*np.prod(stretch,axis=1)))
        eq=self.strain_hull_equations
        return bool(np.all(e@eq[:,:3].T+eq[:,3]<=1e-10))

    def check_selected(self,result):
        # Actual selected law must be the calibrated material, with
        # chart-relative grain orientation allowed to vary independently.
        names=("warp","weft","shear","coupling","min_stretch","max_stretch","max_abs_cosine")
        for laws in result["chart_material_laws"]:
            for law in laws:
                if any(not np.array_equal(law[name],getattr(self.law,name)) for name in names):
                    raise ValueError("selected material differs from measured law")
        rows=result["assembled_physics"]["histories"]
        return bool(rows) and all(self.check_response(r["result"]["mechanical"]["response"])
                   for r in rows)


def calibrate_membrane(training,holdout,*,material_lot,measurement_provenance,
                       scope,min_stretch,max_stretch,max_abs_cosine,
                       max_condition=1e6,grain_angle_rad=0.):
    """Deterministic bounded inverse for the four actual N/m coefficients.

    Absolute force error includes instrument, geometry and model error if
    those are known. Conditional coefficient box assumes exact design
    matrix and one constant law explaining all training measurements.
    Held-out residuals are checked, not used for parameter fitting.
    """
    train=tuple(training); test=tuple(holdout)
    if (not train or not test or not isinstance(material_lot,str) or not material_lot.strip()
            or not isinstance(measurement_provenance,str) or not measurement_provenance.strip()
            or scope not in ("synthetic","measured_coupon")
            or not np.isfinite(max_condition) or max_condition<1):
        raise ValueError("explicit calibration provenance and independent holdout required")
    if ({r.specimen_id for r in train}&{r.specimen_id for r in test}
            or len({r.evidence_id for r in train+test})!=len(train+test)):
        raise ValueError("training and holdout evidence must be independent")
    policy=MembraneLaw(1.,1.,1.,0.,tuple(min_stretch),tuple(max_stretch),
                       max_abs_cosine,grain_angle_rad)
    def stack(rows):
        pieces=[_coupon(r,policy) for r in rows]
        return tuple(np.concatenate(p,axis=0) for p in zip(*pieces))
    A,y,err,e=stack(train)
    B,z,eta,h=stack(test)
    D=A/err[:,None]
    u,s,vh=np.linalg.svd(D,full_matrices=False)
    if len(s)!=4 or s[-1]<=0 or s[0]/s[-1]>max_condition:
        raise ValueError("unidentifiable or ill-conditioned membrane coefficients")
    inverse=(vh.T/s)@u.T
    k=inverse@(y/err)
    train_res=A@k-y
    test_res=B@k-z
    if np.any(np.abs(train_res)>err) or np.any(np.abs(test_res)>eta):
        raise ValueError("measured force residual exceeds declared error")
    radius=np.abs(inverse).sum(axis=1)
    low=k-radius; high=k+radius
    if (not np.isfinite(k).all() or not np.isfinite(radius).all()
            or np.min(low[:3])<=0
            or max(abs(low[3]),abs(high[3]))>=np.sqrt(low[0])*np.sqrt(low[1])):
        raise ValueError("measurement uncertainty does not certify positive constitutive box")
    law=replace(policy,warp=float(k[0]),weft=float(k[1]),shear=float(k[2]),coupling=float(k[3]))
    try:
        hull=ConvexHull(e)
    except QhullError as exc:
        raise ValueError("training strain support does not span three strain coordinates") from exc
    eq=hull.equations.copy()
    if np.any(h@eq[:,:3].T+eq[:,3]>1e-10):
        raise ValueError("holdout strain outside training support")
    eq.setflags(write=False)
    evidence={"scope":scope,"material_lot":material_lot,"provenance":measurement_provenance,
        "training_evidence":[{"specimen":r.specimen_id,"id":r.evidence_id,"sha256":coupon_digest(r)} for r in train],
        "holdout_evidence":[{"specimen":r.specimen_id,"id":r.evidence_id,"sha256":coupon_digest(r)} for r in test],
        "coefficient_order":["warp","weft","shear","coupling"],
        "coefficients_n_per_m":k.tolist(),"conditional_error_n_per_m":radius.tolist(),
        "strain_hull_equations":eq.tolist(),"weighted_condition":float(s[0]/s[-1]),
        "max_training_residual_n":float(np.max(np.abs(train_res))),
        "max_holdout_residual_n":float(np.max(np.abs(test_res))),
        "claim":"constant-law coupon fit; conditional parameter bound; no safety or uniform interpolation validation",
        "promotion":0}
    return CalibratedMembrane(law,tuple(map(float,radius)),eq,evidence)
