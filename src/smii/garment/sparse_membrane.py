"""Sparse positive membrane metric for safeguarded nonlinear descent.

The Gauss-Newton term is the strain Jacobian pullback of the actual
constitutive metric. It omits stress/geometric Hessian and shell/contact
curvature; never interpret it as a stability or exact Newton certificate.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from .joint_metric import MembraneLaw


def membrane_metric(rest_uv,faces,xyz,law):
    f=np.asarray(faces)
    x=np.asarray(xyz,dtype=float)
    u=np.asarray(rest_uv,dtype=float)
    if (f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in "iu" or not len(f)
            or f.min()<0 or f.max()>=len(x) or x.ndim!=2 or x.shape[1]!=3
            or u.shape!=(len(f),3,2) or not np.isfinite(x).all() or not np.isfinite(u).all()):
        raise ValueError("invalid sparse membrane metric domain")
    laws=(law,)*len(f) if isinstance(law,MembraneLaw) else tuple(law)
    if len(laws)!=len(f) or not all(isinstance(l,MembraneLaw) for l in laws):
        raise ValueError("invalid sparse membrane law")
    rows=[]; cols=[]; data=[]
    for ids,uv,l in zip(f,u,laws):
        du=(uv[1:]-uv[0]).T
        det=np.linalg.det(du)
        if not np.isfinite(det) or det<=0:
            raise ValueError("invalid rest metric")
        inv=np.linalg.inv(du)
        co,si=np.cos(l.grain_angle_rad),np.sin(l.grain_angle_rad)
        grain=np.array([[co,-si],[si,co]])
        G=np.vstack((-inv.sum(axis=0),inv))@grain
        F=x[ids].T@G
        J=np.stack((np.outer(G[:,0],F[:,0]).ravel(),
                    np.outer(G[:,1],F[:,1]).ravel(),
                    (np.outer(G[:,0],F[:,1])+np.outer(G[:,1],F[:,0])).ravel()))
        C=np.array([[l.warp,l.coupling,0.],[l.coupling,l.weft,0.],[0.,0.,l.shear]])
        H=(det/2)*(J.T@C@J)
        dof=(3*ids[:,None]+np.arange(3)).ravel()
        rows.extend(np.repeat(dof,9)); cols.extend(np.tile(dof,9)); data.extend(H.ravel())
    result=sparse.coo_matrix((data,(rows,cols)),shape=(x.size,x.size)).tocsc()
    result.eliminate_zeros()
    if not np.isfinite(result.data).all():
        raise ValueError("nonfinite sparse membrane metric")
    return result


def stitch_metric(node_count,terms,xyz=None):
    """Exact PSD Hessian of actual paired zero-gap spring energies."""
    from .shell_energy import StitchSprings
    from .consistent_physics import ConsistentSeam
    H=sparse.csc_matrix((3*node_count,3*node_count))
    for term in terms:
        if hasattr(term,'tangent_metric'):
            H=H+term.tangent_metric(xyz)
            continue
        if hasattr(term,'mechanical_metric'):
            H=H+term.mechanical_metric()
            continue
        if not isinstance(term,StitchSprings):
            continue
        pairs=term.pairs
        if np.any(pairs>=node_count):
            raise ValueError("stitch tangent incidence outside domain")
        B=sparse.csr_matrix((np.tile([1.,-1.],len(pairs)),
            (np.repeat(np.arange(len(pairs)),2),pairs.ravel())),
            shape=(len(pairs),node_count))
        L=B.T@sparse.diags(term.stiffness_n_per_m)@B
        H=H+sparse.kron(L,sparse.eye(3),format="csc")
    return H


def metric_direction(rest_uv,faces,xyz,law,force,free,*,damping_n_per_m,stored_energy_terms=()):
    if not np.isfinite(damping_n_per_m) or damping_n_per_m<=0:
        raise ValueError("positive metric damping required")
    free=np.asarray(free)
    force=np.asarray(force,dtype=float)
    if free.shape!=np.shape(xyz) or free.dtype.kind!='b' or force.shape!=free.shape or not np.isfinite(force).all() or not np.any(free):
        raise ValueError('invalid sparse free-force domain')
    mask=free.ravel()
    rhs=np.asarray(force,dtype=float).ravel()[mask]
    H=membrane_metric(rest_uv,faces,xyz,law)+stitch_metric(len(xyz),stored_energy_terms,xyz)
    H=H[mask,:][:,mask]+damping_n_per_m*sparse.eye(mask.sum(),format="csc")
    v=spsolve(H,rhs)
    if not np.isfinite(v).all() or (np.any(rhs!=0.) and rhs@v<=0.):
        raise ValueError("invalid metric descent")
    result=np.zeros(np.shape(xyz),dtype=float)
    result.ravel()[mask]=v
    return result
