"""tests of Ekf_slam and the fix_pi angle wrap it depends on

The regression this pins: fix_pi rounded in units of pi instead of 2*pi,
which shifted every bearing in (-pi,-pi/2) and (pi/2,pi) by pi, and the
bearing innovation of the measurement update was not wrapped, so a
measurement crossing the -pi, pi cut injected a +-2pi error.
"""

import numpy as np
from nail101.interface import fix_pi, Control_xy
from nail101.environment import demo_book_dots
from nail101.ekf_slam import Ekf_slam

EPSILON=0.0001


def test_fix_pi_keeps_angles_in_range():
    """an angle already in (-pi,pi) must not be moved"""
    for phi in [0.0,0.3,1.0,2.0,3.0,-0.3,-2.0,-3.0,np.pi/2,-np.pi/2]:
        assert abs(fix_pi(phi)-phi)<EPSILON

def test_fix_pi_wraps_out_of_range():
    """2*pi periodicity, the -pi,pi range"""
    assert abs(fix_pi(0)-0)<EPSILON
    assert abs(fix_pi(np.pi/2+2*np.pi)-np.pi/2)<EPSILON
    assert abs(fix_pi(-np.pi/2-2*np.pi)+np.pi/2)<EPSILON
    assert abs(fix_pi(4*np.pi/2-0.1)-(4*np.pi/2-0.1-2*np.pi))<EPSILON

def initialize_feature_geometry():
    """a landmark is initialized at mu + r*(cos,sin) of the absolute bearing"""
    env=demo_book_dots()
    ekf=Ekf_slam(N_OBS=2,INFTY=10**7,env=env,Q=np.diag([1,0.1,0.01]))
    mu=np.array([10.,20.,0.5])
    (x,y,s)=ekf.initialize_feature((4.0,0.5,1.5),mu)
    assert abs(x-(10+4*np.cos(0.5+0.5)))<EPSILON
    assert abs(y-(20+4*np.sin(0.5+0.5)))<EPSILON
    assert s==1.5

def _converge(bearing,seed=5,n=8,Q=np.diag([1,0.1,0.01])):
    """observe one landmark 5m away at the given bearing, return the estimate"""
    env=demo_book_dots()
    ekf=Ekf_slam(N_OBS=2,INFTY=10**7,env=env,Q=Q)
    np.random.seed(seed)
    for i in range(n):
        ekf.measurement([(5.0+np.random.normal(0,0.3),
                          bearing+np.random.normal(0,0.02),0.5)])
    return(ekf.mean[3:5].copy())

def test_converges_to_landmark_ahead():
    e=_converge(0.0)
    assert np.hypot(e[0]-5,e[1])<0.5

def test_converges_to_landmark_behind_the_cut():
    """the regression: a bearing of pi is on the -pi,pi cut"""
    e=_converge(np.pi)
    assert np.hypot(e[0]+5,e[1])<0.5
    assert e[0]<0,"the landmark must stay on the side it was measured on"

def test_converges_to_landmark_to_the_left():
    e=_converge(np.pi/2)
    assert np.hypot(e[0],e[1]-5)<0.5

def test_more_observations_improve_the_estimate():
    coarse=np.hypot(_converge(np.pi,n=4)[0]+5,_converge(np.pi,n=4)[1])
    fine=np.hypot(_converge(np.pi,n=40)[0]+5,_converge(np.pi,n=40)[1])
    assert fine<coarse

def test_correspondence_finds_the_slot_of_a_signature():
    env=demo_book_dots()
    ekf=Ekf_slam(N_OBS=len(env.map),INFTY=10**7,env=env,Q=np.diag([1,0.1,0.01]))
    for (j,f) in enumerate(env.map):
        assert ekf.correspondence(f.signature)==j
    assert ekf.correspondence(99.9)is None

def test_measurement_skips_unsignature_beams():
    """beams with no signature carry no information, the belief is untouched"""
    env=demo_book_dots()
    ekf=Ekf_slam(N_OBS=2,INFTY=10**7,env=env,Q=np.diag([1,0.1,0.01]))
    (mean,sigma)=(ekf.mean.copy(),ekf.sigma.copy())
    ekf.measurement([(3.0,0.2,None)])
    assert np.allclose(ekf.mean,mean)and np.allclose(ekf.sigma,sigma)

def test_covariance_stays_finite():
    env=demo_book_dots()
    ekf=Ekf_slam(N_OBS=len(env.map),INFTY=10**7,env=env,Q=np.diag([1,0.1,0.01]))
    np.random.seed(0)
    for i in range(20):
        ekf.measurement([(5.0+np.random.normal(0,0.5),
                          np.pi+np.random.normal(0,0.05),0.5)])
    assert np.isfinite(ekf.sigma).all()

def test_map_frame_starts_at_the_robot():
    """EKF-SLAM anchors the map in the initial robot pose, the robot
    estimate is 0 until it moves and the landmarks are initialized
    relative to it, not in the coordinates of the simulation"""
    env=demo_book_dots()
    ekf=Ekf_slam(N_OBS=2,INFTY=10**7,env=env,Q=np.diag([1,0.1,0.01]))
    assert np.allclose(ekf.mean[:3],[0,0,0])
    ekf.measurement([(5.0,0.0,0.5)])
    assert abs(ekf.mean[3]-5)<0.5,"a landmark ahead of the start is at x=5"

def test_motion_moves_the_robot_estimate():
    env=demo_book_dots()
    ekf=Ekf_slam(N_OBS=2,INFTY=10**7,env=env,Q=np.diag([1,0.1,0.01]))
    ekf.motion(np.array([3.0,4.0]))
    assert np.hypot(ekf.mean[0]-3,ekf.mean[1]-4)<0.5


def first_observation(n_obs=2,Q=np.diag([1,0.1,0.01])):
    """a filter with one landmark observed exactly once"""
    env=demo_book_dots()
    ekf=Ekf_slam(N_OBS=n_obs,INFTY=10**7,env=env,Q=Q)
    ekf.measurement([(5.0,0.3,0.5)])
    return(ekf)

def test_first_observation_replaces_the_infinity_covariance():
    """the regression: Sigma_jj stayed at INFTY and the landmark was only
    usable after a second, initialization-only measurement; the
    triangulation covariance A Sigma_rr A^T + B Q B^T makes the next
    measurement an ordinary update"""
    ekf=first_observation()
    k=3
    assert ekf.observed[0],"a feature is observed after its first measurement"
    var=np.diag(ekf.sigma)[k:k+3]
    assert (var<10**7).all(),f"variance must leave INFTY, got {var}"
    assert (var>0).all(),"the measurement noise alone bounds the position"
    # the range/bearing noise must show up as anisotropy across the beam,
    # a landmark 5m ahead is localized across it by sigma_phi*r
    assert var[1]>var[0],f"cross-beam uncertainty must exceed along-beam, got {var}"

def test_robot_landmark_cross_covariance():
    """Sigma_rj = Sigma_rr A^T: a landmark triangulated from the anchor
    pose, which the map frame takes as certain, is uncorrelated with the
    robot and stays so under motion (Sigma' = G Sigma G^T with a block
    diagonal G maps 0 to 0). A landmark observed later, from an already
    uncertain pose, inherits that uncertainty as a correlation."""
    env=demo_book_dots()
    ekf=Ekf_slam(N_OBS=2,INFTY=10**7,env=env,Q=np.diag([1,0.1,0.01]))
    ekf.measurement([(5.0,0.3,0.5)])         # slot 0, anchor pose certain
    ekf.motion(np.array([0.5,0.2]))          # now the robot is uncertain
    assert np.diag(ekf.sigma)[0]>0,"motion must make the robot pose uncertain"
    assert np.allclose(ekf.sigma[:3,3:6],0),\
        "a landmark anchored at the certain start pose stays uncorrelated"
    ekf.measurement([(4.0,0.1,1.5)])         # slot 1, from an uncertain pose
    assert abs(ekf.sigma[0,6])>0,"a robot pose error east shifts this landmark east"
    assert np.isclose(ekf.sigma[0,6],ekf.sigma[0,0]),"Sigma_rj = Sigma_rr A^T with A = I at theta=0"

def test_initialization_covariance_matches_finite_differences():
    """Sigma_jj = A Sigma_rr A^T + B Q B^T with the true Jacobians of the
    triangulation x_j = f(x_r, z), estimated numerically"""
    Q=np.diag([0.7,0.05,0.02])
    env=demo_book_dots()
    ekf=Ekf_slam(N_OBS=2,INFTY=10**7,env=env,Q=Q)
    mu=np.array([2.0,-1.0,0.4])
    z=(5.0,0.3,0.5)
    # f(mu,z) built from the public mean formula, differentiated numerically
    def f(m,zz):
        (x,y,s)=ekf.initialize_feature(zz,mu=m)
        return(np.array([x,y,s]))
    h=1e-6
    A=np.zeros((3,3))
    for i in range(3):
        dm=np.zeros(3)
        dm[i]=h
        A[:,i]=(f(mu+dm,z)-f(mu-dm,z))/(2*h)
    B=np.zeros((3,3))
    for i in range(3):
        zp=list(z)
        zm=list(z)
        zp[i]+=h
        zm[i]-=h
        B[:,i]=(f(mu,zp)-f(mu,zm))/(2*h)
    # robot starts with zero covariance, give it one
    ekf.sigma[:3,:3]=np.diag([2.0,1.5,0.05])
    ekf.initialize_feature_covariance(0,z,mu)
    expected=A @ ekf.sigma[:3,:3] @ A.T + B @ Q @ B.T
    assert np.allclose(ekf.sigma[3:6,3:6],expected,rtol=1e-4,atol=1e-6),\
        f"Sigma_jj wrong\n got {ekf.sigma[3:6,3:6]}\n exp {expected}"
    # cross-covariance Sigma_rj = Sigma_rr A^T, positive: a robot pose
    # error east shifts the landmark estimate east, not west
    assert np.allclose(ekf.sigma[:3,3:6],ekf.sigma[:3,:3] @ A.T,rtol=1e-4,atol=1e-6)
    assert ekf.sigma[0,3]>0,"same-sign robot/landmark correlation"

def test_first_measurement_is_not_counted_twice():
    """the initializing measurement is used up, the mean stays at the
    triangulated position instead of being pulled by its own innovation"""
    ekf=first_observation()
    (x,y,s)=ekf.initialize_feature((5.0,0.3,0.5),mu=np.zeros(3))
    assert abs(ekf.mean[3]-x)<EPSILON and abs(ekf.mean[4]-y)<EPSILON

def test_second_measurement_is_an_ordinary_update():
    """before the fix this took three measurements, the second one only
    initializing; now the estimate starts improving from the second"""
    env=demo_book_dots()
    ekf=Ekf_slam(N_OBS=2,INFTY=10**7,env=env,Q=np.diag([1,0.1,0.01]))
    ekf.measurement([(5.0,0.0,0.5)])
    var1=np.diag(ekf.sigma)[3]
    ekf.measurement([(5.0,0.0,0.5)])
    var2=np.diag(ekf.sigma)[3]
    assert var2<var1,"a second identical measurement reduces the uncertainty"

def test_covariance_symmetric_and_finite_after_updates():
    env=demo_book_dots()
    ekf=Ekf_slam(N_OBS=len(env.map),INFTY=10**7,env=env,Q=np.diag([4.,0.02,0.01]))
    np.random.seed(1)
    for i in range(15):
        ekf.measurement([(5.0+np.random.normal(0,0.5),
                          np.pi+np.random.normal(0,0.1),0.5),
                         (4.0+np.random.normal(0,0.5),
                          0.2+np.random.normal(0,0.1),1.5)])
        ekf.motion(np.array([0.3,0.2]))
    assert np.allclose(ekf.sigma,ekf.sigma.T)
    assert np.isfinite(ekf.sigma).all()
    eig=np.linalg.eigvalsh(ekf.sigma)
    assert eig.min()>-1e-6,f"covariance must stay PSD, min eig {eig.min()}"

def test_convergence_faster_than_the_two_step_initialization():
    """n=3 measurements: the old code had one usable update by then,
    this has two, the estimate must not be worse"""
    e=_converge(0.4,n=3)
    assert np.hypot(e[0]-5*np.cos(0.4),e[1]-5*np.sin(0.4))<1.0
