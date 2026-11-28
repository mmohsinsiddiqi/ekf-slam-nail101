"""tests of Kalman_filter covering the Q handling (len(Q)==1 and len(Q)>1)
and the None-based control/measurement API of step

the expected values are computed here with an independent textbook
implementation (prediction + Kalman update written out directly)
"""

import numpy as np
from nail101.filters import Kalman_filter, demo_kalman_model

EPSILON=0.0001

def demo_matrices():
    """the demo_kalman_model matrices, for building filters with modified Q"""
    A=np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]])
    s2=1; corel=s2/2*0.99
    R=np.array([[s2/4,0,corel,0],[0,s2/4,0,corel],[corel,0,s2,0],[0,corel,0,s2]])
    B=np.array([[1/2,0],[0,1/2],[1,0],[0,1]])
    C=np.array([[1,0,0,0],[0,1,0,0]])
    return(A,B,C,R)

def kf_textbook_step(mean, sigma, A, B, R, C, Q, control, measurement):
    """independent reference implementation of one kalman step"""
    if control is None:
        (mean_bar, sigma_bar)=(mean, sigma)
    else:
        mean_bar=A @ mean + B @ control
        sigma_bar=A @ sigma @ A.T + R
    if measurement is None:
        return(mean_bar, sigma_bar)
    K=sigma_bar @ C.T @ np.linalg.inv(C @ sigma_bar @ C.T + Q)
    return(mean_bar + K @ (measurement - C @ mean_bar),
           (np.eye(A.shape[0]) - K @ C) @ sigma_bar)

mean0=np.array([1.,2.,0.5,0.5])
sigma0=np.array([[2.,0.1,0.,0.],[0.1,2.,0.,0.],[0.,0.,1.,0.2],[0.,0.,0.2,1.]])

def test_full_step_Q_matrix():
    """len(Q)>1: Q as a 2x2 covariance matrix, prediction + update"""
    (A,B,C,R)=demo_matrices()
    Q=np.array([[1.,0.2],[0.2,2.]])
    kf=Kalman_filter(['x','y','dx','dy'],A,B,C,R,Q)
    control=np.array([0.3,-0.2]); measurement=np.array([1.4,2.3])
    (mean,sigma)=kf.step(mean0,sigma0,control,measurement)
    (e_mean,e_sigma)=kf_textbook_step(mean0,sigma0,A,B,R,C,Q,control,measurement)
    assert(np.allclose(mean,e_mean,atol=EPSILON) and np.allclose(sigma,e_sigma,atol=EPSILON))

def test_full_step_Q_vector_of_variances():
    """len(Q)>1: Q as a 1d vector of variances == Q as diag(Q)"""
    (A,B,C,R)=demo_matrices()
    control=np.array([0.3,-0.2]); measurement=np.array([1.4,2.3])
    ref=kf_textbook_step(mean0,sigma0,A,B,R,C,np.diag([1.,2.]),control,measurement)
    kf=Kalman_filter(['x','y','dx','dy'],A,B,C,R,np.array([1.,2.]))
    (mean,sigma)=kf.step(mean0,sigma0,control,measurement)
    assert(np.allclose(mean,ref[0],atol=EPSILON) and np.allclose(sigma,ref[1],atol=EPSILON))

def test_scalar_measurement_Q_len_1():
    """len(Q)==1: single measurement component, Q of any shape, 1d C

    the notebook idiom Kalman_filter('x,dx',A,G,np.array([1,0]),R,np.array([10]))
    """
    A=np.array([[1.,1.],[0.,1.]]); G=np.array([[0.5],[1.]]); R=np.array([[0.01,0.],[0.,1.]])
    C=np.array([1,0])   # 1d on purpose, as used in the notebooks
    m=np.array([1.,2.]); s=np.array([[4.,3.],[3.,5.]])
    control=np.array([0.4]); measurement=np.array([5.])
    e=kf_textbook_step(m,s,A,G,R,np.array([[1,0]]),np.array([[10.]]),control,measurement)
    for Q in [np.array([10]), np.array([[10]]), np.array(10.), 10.]:
        kf=Kalman_filter('x,dx',A,G,C,R,Q)
        (mean,sigma)=kf.step(m,s,control,measurement)
        assert(np.allclose(mean,e[0],atol=EPSILON) and np.allclose(sigma,e[1],atol=EPSILON)), f"Q={Q}"

def test_scalar_measurement_2d_C():
    """len(Q)==1 with C passed as a (1,n) matrix"""
    A=np.array([[1.,1.],[0.,1.]]); G=np.array([[0.5],[1.]]); R=np.array([[0.01,0.],[0.,1.]])
    C=np.array([[1,0]])
    m=np.array([1.,2.]); s=np.array([[4.,3.],[3.,5.]])
    control=np.array([0.4]); measurement=np.array([5.])
    e=kf_textbook_step(m,s,A,G,R,C,np.array([[10.]]),control,measurement)
    kf=Kalman_filter('x,dx',A,G,C,R,np.array([10]))
    (mean,sigma)=kf.step(m,s,control,measurement)
    assert(np.allclose(mean,e[0],atol=EPSILON) and np.allclose(sigma,e[1],atol=EPSILON))

def test_control_none_prediction_skipped():
    """a None control skips the prediction, update still applied"""
    kf=demo_kalman_model()
    measurement=np.array([1.4,2.3])
    (mean,sigma)=kf.step(mean0,sigma0,None,measurement)
    e=kf_textbook_step(mean0,sigma0,kf.A,kf.B,kf.R,kf.C,kf.Q,None,measurement)
    assert(np.allclose(mean,e[0],atol=EPSILON) and np.allclose(sigma,e[1],atol=EPSILON))
    # belief alone must not move without prediction when there is no measurement either
    (mean,sigma)=kf.step(mean0,sigma0,None,None)
    assert(np.allclose(mean,mean0) and np.allclose(sigma,sigma0))

def test_measurement_none_update_skipped():
    """a None measurement (or the default) leaves the prediction, no update"""
    kf=demo_kalman_model()
    control=np.array([0.3,-0.2])
    (mean,sigma)=kf.step(mean0,sigma0,control,None)
    e=kf_textbook_step(mean0,sigma0,kf.A,kf.B,kf.R,kf.C,kf.Q,control,None)
    assert(np.allclose(mean,e[0],atol=EPSILON) and np.allclose(sigma,e[1],atol=EPSILON))
    # the ekf_slam call signature: control positional only
    (mean2,sigma2)=kf.step(mean0,sigma0,control)
    assert(np.allclose(mean2,mean) and np.allclose(sigma2,sigma))

def test_Q_scalar_isotropic_for_multidim_measurement():
    """a single variance used for a 2-component measurement acts as variance*eye"""
    kf=demo_kalman_model()
    kf.Q=np.array(2.0)
    control=np.array([0.3,-0.2]); measurement=np.array([1.4,2.3])
    (mean,sigma)=kf.step(mean0,sigma0,control,measurement)
    kf_iso=demo_kalman_model(); kf_iso.Q=2.0*np.eye(2)
    (iso_mean,iso_sigma)=kf_iso.step(mean0,sigma0,control,measurement)
    assert(np.allclose(mean,iso_mean,atol=EPSILON) and np.allclose(sigma,iso_sigma,atol=EPSILON))

def test_Q_shape_mismatch_raises():
    """an unusable Q raises instead of computing silently wrong results"""
    kf=demo_kalman_model()
    kf.Q=np.array([1.,2.,3.])
    try:
        kf.step(mean0,sigma0,np.array([0.,0.]),np.array([1.,2.]))
        assert(False)
    except ValueError:
        pass

def test_demo_model_regression():
    """the standard demo model (Q=eye(2)) behaves as the textbook filter over several steps"""
    kf=demo_kalman_model()
    rng=np.random.default_rng(1)
    (m,s)=(mean0.copy(),sigma0.copy())
    e_mean=mean0.copy(); e_sigma=sigma0.copy()
    for i in range(10):
        control=rng.normal(size=2); measurement=rng.normal(size=2)
        (m,s)=kf.step(m,s,control,measurement)
        (e_mean,e_sigma)=kf_textbook_step(e_mean,e_sigma,kf.A,kf.B,kf.R,kf.C,kf.Q,control,measurement)
    assert(np.allclose(m,e_mean,atol=EPSILON) and np.allclose(s,e_sigma,atol=EPSILON))
    # covariance stays symmetric and positive definite
    assert(np.allclose(s,s.T) and np.all(np.linalg.eigvalsh(s)>0))
