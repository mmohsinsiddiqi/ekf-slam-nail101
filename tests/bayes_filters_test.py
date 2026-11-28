"""tests of binary_bayes_filter and discrete_filter

the expected values are the ground truths stored in the notebooks:
chapter2.ipynb (faulty sensor sequence, HMM example cell 28) and
particle.ipynb (door measurements cell 21)
"""

import numpy as np
from nail101.filters import binary_bayes_filter, discrete_filter

EPSILON=0.0001

def test_binary_door_sequence():
    """particle.ipynb: prior 0.7, measurements z1,z1,z1,nz1 -> 0.9142857142857143"""
    pxz=dict({'z1':0.7*0.6/(0.7*0.6+0.3*0.3),
              'nz1':0.7*0.4/(0.7*0.4+0.3*0.7),
              'z2':0.7*0.5/(0.7*0.5+0.3*0.6),
              'nz2':0.7*0.5/(0.7*0.5+0.3*0.4)})
    bf=binary_bayes_filter(np.log(0.7/0.3), pxz)
    l=bf.l0
    for z in ['z1','z1','z1','nz1']:
        l=bf.update(l,z)
    assert abs(bf.bel(l)-0.9142857142857143)<EPSILON

def test_binary_faulty_sensor():
    """chapter2.ipynb: p_faulty=0.01, ten 'below' readings, the whole printed sequence"""
    p_faulty=0.01
    p_below=p_faulty+1/3*(1-p_faulty)
    bf=binary_bayes_filter(np.log(p_faulty/(1-p_faulty)), {'below':p_faulty/p_below, 'above':0})
    expected=[0.0100,0.0294,0.0833,0.2143,0.4500,0.7105,0.8804,0.9567,0.9851,0.9950,0.9983]
    lt=bf.l0
    assert abs(bf.bel(lt)-expected[0])<EPSILON
    for p in expected[1:]:
        lt=bf.update(lt,'below')
        assert abs(bf.bel(lt)-p)<EPSILON

def test_binary_zero_probability_entry():
    """an entry pxz=0 (a measurement impossible under x) drives belief to 0, absorbing"""
    bf=binary_bayes_filter(np.log(0.5), {'z':0.0, 'nz':0.6})
    l=bf.update(bf.l0,'z')
    assert bf.bel(l)==0.0
    l=bf.update(l,'nz')
    assert bf.bel(l)==0.0

def test_discrete_hmm_example():
    """chapter2.ipynb cell 28: obs sequence C,C,C,S over the sunny/cloudy/rainy model"""
    PI=np.array([1.,0.,0.])
    A=np.array([[0.8,0.2,0.0],[0.4,0.4,0.2],[0.2,0.6,0.2]])
    C=np.array([[0.6,0.4,0],[0.3,0.7,0],[0,0,1]])
    df=discrete_filter(A.T,C)
    p=PI.copy()
    for z in [1,1,2,0]:
        p=df.step(p,z)
        assert abs(np.sum(p)-1)<EPSILON
    assert np.allclose(p,[0.4,0.6,0.],atol=EPSILON)

def test_discrete_step_does_not_alias_input():
    """stepping twice from the same belief gives the same result"""
    A=np.array([[0.8,0.2],[0.2,0.8]])
    C=np.array([[0.9,0.3],[0.1,0.7]])
    df=discrete_filter(A.T,C)
    bel=np.array([0.5,0.5])
    p1=df.step(bel,0)
    p2=df.step(bel,0)
    assert np.allclose(p1,p2)
    assert np.allclose(bel,[0.5,0.5])
