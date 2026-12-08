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


@dataclass(frozen=True)
class ThermalCouponObservation:
    specimen_id: str
    evidence_id: str
    xyz_m: np.ndarray
    faces: np.ndarray
    temperature_k: np.ndarray
    heat_channels: np.ndarray
    heat_w: np.ndarray
    absolute_error_w: np.ndarray


def _thermal_coupon(row):
    from .separator_design import thermal_face_matrix
    x=np.asarray(row.xyz_m,dtype=float)
    f=np.asarray(row.faces)
    t=np.asarray(row.temperature_k,dtype=float)
    W=np.asarray(row.heat_channels,dtype=float)
    y=np.asarray(row.heat_w,dtype=float)
    err=np.asarray(row.absolute_error_w,dtype=float)
    n=len(x)
    if (not row.specimen_id or not row.evidence_id or x.shape!=(n,3)
            or f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in "iu"
            or not len(f) or f.min()<0 or f.max()>=n or set(f.ravel())!=set(range(n))
            or t.shape!=(n,) or np.any(t<=0)
            or W.ndim!=2 or W.shape[1]!=n or not len(W)
            or y.shape!=(len(W),) or err.shape!=y.shape or np.any(err<=0)
            or not all(np.isfinite(v).all() for v in (x,t,W,y,err))):
        raise ValueError("invalid measured thermal coupon")
    unit=np.zeros(n)
    for face in f:
        # Unit sheet coefficient, same triangle operator as actual solve.
        # Subtract the constant-temperature mode before multiplication.
        np.add.at(unit,face,thermal_face_matrix(x[face],1.)@(t[face]-t[face[0]]))
    h=sha256(json.dumps([row.specimen_id,row.evidence_id],ensure_ascii=False).encode())
    for name in ("xyz_m","faces","temperature_k","heat_channels","heat_w","absolute_error_w"):
        a=np.ascontiguousarray(getattr(row,name),dtype="<i8" if name=="faces" else "<f8")
        h.update(name.encode()); h.update(json.dumps(a.shape).encode()); h.update(a.tobytes())
    return W@unit,y,err,t,{"specimen":row.specimen_id,"id":row.evidence_id,"sha256":h.hexdigest()}


@dataclass(frozen=True)
class CalibratedSheet:
    conductance_w_per_k: float
    interval_w_per_k: tuple
    temperature_bounds_k: tuple
    evidence: dict

    def conductance_for_design(self,design_id,domain,uv,laws):
        return np.full(len(laws),self.conductance_w_per_k)

    def check_selected(self,result):
        rows=result["assembled_physics"]["histories"]
        lo,hi=self.temperature_bounds_k
        for row in rows:
            thermal=row["result"]["thermal"]
            if not np.all(thermal["sheet_conductance_w_per_k"]==self.conductance_w_per_k):
                raise ValueError("selected sheet conductance differs from measured law")
            t=thermal["temperature_k"]
            if np.any(t<lo-1e-9) or np.any(t>hi+1e-9):
                return False
        return bool(rows)


def calibrate_sheet(training,holdout,*,material_lot,measurement_provenance,scope):
    """Identify a constant isotropic sheet conductance in W/K.

    Assumes measured net in-plane heat channels with other heat paths
    removed or included in declared absolute error. Exact-in-model
    scalar interval intersection; independent held-out test, no claim
    about through-thickness transfer, convection or transient storage.
    """
    train=tuple(training); test=tuple(holdout)
    if (not train or not test or not isinstance(material_lot,str) or not material_lot.strip()
            or not isinstance(measurement_provenance,str) or not measurement_provenance.strip()
            or scope not in ("synthetic","measured_coupon")):
        raise ValueError("explicit thermal provenance and holdout required")
    if ({r.specimen_id for r in train}&{r.specimen_id for r in test}
            or len({r.evidence_id for r in train+test})!=len(train+test)):
        raise ValueError("thermal training and holdout must be independent")
    a=tuple(_thermal_coupon(r) for r in train)
    b=tuple(_thermal_coupon(r) for r in test)
    low,high=0.,np.inf
    for unit,y,err,_,_ in a:
        for u,v,d in zip(unit,y,err):
            if u==0.:
                if abs(v)>d:
                    raise ValueError("nonzero heat in zero-response channel")
                continue
            ends=sorted(((v-d)/u,(v+d)/u))
            low=max(low,ends[0]); high=min(high,ends[1])
    if not np.isfinite([low,high]).all() or low<=0 or high<low:
        raise ValueError("unidentifiable, inconsistent or nonpositive sheet conductance interval")
    k=low+(high-low)/2
    lo=min(float(r[3].min()) for r in a)
    hi=max(float(r[3].max()) for r in a)
    if lo>=hi:
        raise ValueError("thermal training has no temperature variation")
    if not any(np.any(r[0]!=0.) for r in b):
        raise ValueError("thermal holdout has no informative heat channel")
    residual=max(float(np.max(np.abs(k*r[0]-r[1]))) for r in b)
    for u,y,err,t,_ in b:
        if np.any(np.abs(k*u-y)>err) or t.min()<lo or t.max()>hi:
            raise ValueError("thermal holdout residual or temperature range refused")
    evidence={"scope":scope,"material_lot":material_lot,"provenance":measurement_provenance,
              "training_evidence":[r[4] for r in a],"holdout_evidence":[r[4] for r in b],
              "conductance_w_per_k":k,"conditional_interval_w_per_k":[low,high],
              "training_temperature_bounds_k":[lo,hi],"max_holdout_residual_w":residual,
              "claim":"constant in-plane sheet fit, conditional interval; no full thermal or safety validation",
              "promotion":0}
    return CalibratedSheet(k,(low,high),(lo,hi),evidence)
