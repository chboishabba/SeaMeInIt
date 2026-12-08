import numpy as np
import pytest
from smii.garment.separator_design import solve_thermal_separator
from smii.garment.sparse_membrane import membrane_metric
from smii.garment.membrane_equilibrium import solve_membrane_equilibrium
from smii.garment.joint_metric import MembraneLaw,metric_response


def grid(k):
    x=np.array([(i,j,0.) for j in range(k) for i in range(k)],float)
    f=np.array([t for j in range(k-1) for i in range(k-1)
        for a in (j*k+i,) for t in ((a,a+1,a+k+1),(a,a+k+1,a+k))])
    return x,f


def test_sparse_thermal_dense_and_matrix_free_agreement():
    x,f=grid(5)
    fixed={j*5:300. for j in range(5)}|{j*5+4:320. for j in range(5)}
    heat=np.zeros(25)
    heat[12]=.2
    args=(x,f,np.ones(len(f)),fixed,heat,[2,7,12,17,22])
    dense=solve_thermal_separator(*args,backend="dense")
    explicit=solve_thermal_separator(*args,backend="sparse")
    implicit=solve_thermal_separator(*args,backend="sparse",max_schur_entries=1)
    assert implicit["schur"] is None
    assert explicit["thermal_backend"]=="sparse_explicit_schur"
    assert implicit["thermal_backend"]=="sparse_matrix_free_schur"
    for out in (explicit,implicit):
        np.testing.assert_allclose(out["temperature_k"],dense["temperature_k"],atol=1e-10,rtol=0)
        np.testing.assert_allclose(out["free_residual_w"],0.,atol=1e-10)
        assert sum(out["fixed_reaction_w"])==pytest.approx(-.2,abs=1e-10)


def test_large_sparse_thermal_and_original_residual():
    k=41
    x,f=grid(k)
    fixed={j*k:300. for j in range(k)}|{j*k+k-1:320. for j in range(k)}
    heat=np.zeros(len(x))
    heat[len(x)//2]=.2
    out=solve_thermal_separator(x,f,np.ones(len(f)),fixed,heat,
        [j*k+k//2 for j in range(k)],max_schur_entries=1)
    assert out["thermal_backend"]=="sparse_matrix_free_schur"
    assert out["matrix_nnz"]<6*len(x)
    assert out["schur"] is None
    assert max(abs(out["free_residual_w"]))<1e-8
    assert sum(out["fixed_reaction_w"])==pytest.approx(-.2,abs=1e-8)


def test_sparse_metric_rest_hessian_and_actual_descent():
    x,f=grid(2)
    uv=x[:,:2]
    law=MembraneLaw(4.,2.,3.,.5,(.2,.2),(3.,3.),.99,grain_angle_rad=.37)
    H=membrane_metric(uv[f],f,x,law).toarray()
    np.testing.assert_allclose(H,H.T,atol=1e-12)
    assert np.min(np.linalg.eigvalsh(H))>=-1e-12
    rng=np.random.default_rng(4)
    d=rng.normal(size=x.shape)
    def force(y):
        response=metric_response(uv,f,y,law)
        out=np.zeros_like(y)
        np.add.at(out,f.ravel(),response["internal_corner_force_n"].reshape(-1,3))
        return out
    eps=1e-6
    np.testing.assert_allclose(H@d.ravel(),-(force(x+eps*d)-force(x-eps*d)).ravel()/(2*eps),atol=1e-8)
    free=np.zeros_like(x,dtype=bool)
    free[[1,3],0]=True
    load=np.zeros_like(x)
    load[[1,3],0]=.5
    a=solve_membrane_equilibrium(uv,f,x,law,load,free,tolerance_n=1e-7)
    b=solve_membrane_equilibrium(uv,f,x,law,load,free,tolerance_n=1e-7,metric_damping_n_per_m=.05)
    assert a["converged"] and b["converged"] and b["metric_steps"]>0
    np.testing.assert_allclose(a["xyz_m"],b["xyz_m"],atol=2e-7,rtol=0)
    assert np.all(np.diff(b["potential_history_j"])<=0.)
