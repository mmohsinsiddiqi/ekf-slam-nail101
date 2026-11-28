#!/usr/bin/env python3
"""Classes for robot perspective in a kalman filter"""

from dataclasses import dataclass
import numpy as np
import warnings
from scipy.stats import multivariate_normal
import nail101.interface
#from nail101.interface import *

@dataclass
class binary_bayes_filter():
    """ binary_bayes_filter page 94 Probabilistic Robotics

    ## Attributes

    - l0 = log(px/(1-px)) natural logarithm
    - pxz = dict {'zi':px|z}
    """
    l0: float
    pxz : dict
    def update(self,l1,z):
        """update likelihood l1 by measurement z

        uses self.l0 and self.pxz
        """
        px=self.pxz[z]
        eps=np.finfo(float).eps
        px=min(max(px,eps),1-eps)  # keep px in (0,1) to avoid log(0) and div by zero
        lt=l1+ np.log(px/(1-px)) - self.l0
        return(lt)
    def bel(self,l):
        """recalculates likelihood to belief=p(x|measurements)"""
        
        return(1- (1/ (1+ np.exp(l))))

class discrete_filter:
    """ Discrete filter model

        ###    Attributes
        
        - A : pose to pose transition matrix
        - C : pose to measurement transition matrix

    """
    def __init__(self,A,C):
        self.A=A
        self.C=C
    def step(self,bel, measurement):
        """One filter step: motion model followed by a sensor update

        the sensor update multiplies the predicted belief element-wise by
        the column C[:,measurement] of measurement likelihoods p(z|x) and
        normalizes the result, i.e. the eta of Probabilistic Robotics
        box 2.4; the measurement is an index of the row of C

        returns a copy so that the same belief vector can be reused
        """
        bel_hat=self.sample_motion(bel)
        bel_t=self.C[:,measurement]*bel_hat
        summ=np.sum(bel_t)
        if summ==0:
            warnings.warn("sum=0, no normalization", UserWarning)
            return(bel_hat)
        return(bel_t/summ)

    def sample_motion(self,pose):
        """One motion model step, belief (or pose) propagated by self.A

        ## Attributes

        -pose: np.array
        """
        return(self.A @ pose)

    def z_prob(self,bel):
        """Measurement probability distribution of a belief

        returns the vector C @ bel whose i-th entry is the
        probability of the measurement value i

        ## Attributes

        - bel: belief over states, np.array

        """
        return(self.C @ bel)

class histogram_filter():
    """ Histogram (grid) filter, Probabilistic Robotics chapter 4.2

    The state space is split into boxes (bins), the belief is the
    probability of the state being in the box, i.e. a vector of the same
    length as the number of boxes. Both models act on that vector:

    - the motion model follows PR box 2.6 (sampling-based convolution):
      for every box j with a non-zero probability, m_samples states are
      sampled from p(x'|x_j,u) and their probability bel[j]/m_samples is
      accumulated into the boxes they fall into
    - the measurement model multiplies the predicted belief element-wise
      by the likelihood p(z|x_i) of each box center and normalizes

    The centers of the boxes are used as the states passed to the models.

    ### Attributes

    - model: either an environment (motion, sensor, bounds) or a
             Kalman_filter-like model (A, B, R, C, Q) providing the same
             polymorphism as Particle_filter
    - bins:  int or a tuple of ints, the number of boxes per coordinate
    - grid:  the coordinate ranges, a sequence of (min,max) pairs; defaults
             to the environment bounds completed by the heading (-pi,pi);
             required for a Kalman_filter-like model
    - m_samples: number of samples per box in the motion model, the M of
                 PR box 2.6
    - rng:   np.random.Generator used by the Kalman_filter-like motion
             model, None for the global numpy randomness

    The cyclic coordinates - those named theta - wrap around, a sample
    leaving the range of a non-cyclic coordinate is dropped and the
    renormalization of the remainder takes care of it (the eta of PR).
    """

    def __init__(self,model,bins=10,grid=None,m_samples=5,rng=None):
        self.model=model
        if hasattr(model,'A'): # kalman filter model, the state dimension is len(A)
            self.dim=model.A.shape[0]
            coordinates=getattr(model,'pose_coordinates',None)
            self.coordinates=(list(coordinates) if coordinates is not None
                              and len(coordinates)==self.dim
                              else [f'x{i}' for i in range(self.dim)])
            if grid is None:
                raise ValueError("grid of coordinate ranges is required for a model without bounds")
        elif hasattr(model,'bounds'): # environment, the state is (x,y,theta)
            self.dim=3
            self.coordinates=['x','y','theta']
            if grid is None:
                (x_min,y_min,x_max,y_max)=model.bounds
                grid=[(x_min,x_max),(y_min,y_max),(-np.pi,np.pi)]
        else:
            raise ValueError("model provides neither bounds nor A, no motion model to use")
        if len(grid)!=self.dim:
            raise ValueError(f"grid of {len(grid)} ranges does not match a state of {self.dim} coordinates")
        self.grid=[(float(a),float(b)) for (a,b) in grid]
        if any(b<=a for (a,b) in self.grid):
            raise ValueError(f"each grid range must be increasing, got {self.grid}")
        self.cyclic=[c=='theta' for c in self.coordinates]
        if np.isscalar(bins):
            self.bins=(int(bins),)*self.dim
        else:
            self.bins=tuple(int(n) for n in bins)
            if len(self.bins)!=self.dim:
                raise ValueError(f"bins of {len(self.bins)} entries does not match a state of {self.dim} coordinates")
        if any(n<1 for n in self.bins):
            raise ValueError(f"the number of boxes per coordinate must be positive, got {self.bins}")
        self.grid_shape=self.bins
        self.cell_size=np.array([(b-a)/n for ((a,b),n) in zip(self.grid,self.bins)])
        edges=[np.linspace(a,b,n+1)[:-1]+self.cell_size[i]/2
               for i,((a,b),n) in enumerate(zip(self.grid,self.bins))]
        self.centers=np.stack(np.meshgrid(*edges,indexing='ij'),axis=-1).reshape(-1,self.dim)
        self.m_samples=int(m_samples)
        self.rng=rng
        self.bel=np.full(np.prod(self.bins),1/np.prod(self.bins))

    def pose(self,i):
        """State in the box of the flat index i, its center

        returns an interface.Pose_theta for an environment model and a
        np.array for a Kalman_filter-like model, as the motion models of
        the two kinds expect
        """
        center=self.centers[i]
        if hasattr(self.model,'bounds'):
            return(nail101.interface.Pose_theta(*center))
        return(center)

    def bel_array(self):
        """The belief reshaped to the grid, for plotting and inspection"""
        return(self.bel.reshape(self.grid_shape))

    def set_belief(self,bel=None):
        """Sets the prior belief, normalizing the vector

        None resets it to uniform, the grid filter has no sampling to
        initialize.
        """
        if bel is None:
            self.bel=np.full(np.prod(self.bins),1/np.prod(self.bins))
        else:
            bel=np.asarray(bel,dtype=float).reshape(-1)
            if len(bel)!=len(self.bel):
                raise ValueError(f"belief of {len(bel)} entries does not match a grid of {len(self.bel)} boxes")
            if np.any(bel<0):
                raise ValueError("belief probabilities must be non-negative")
            summ=np.sum(bel)
            self.bel=(bel/summ if summ>0
                      else np.full(len(bel),1/len(bel)))
        return(self.bel)

    def index(self,state):
        """Flat index of the box containing the state, None if outside

        cyclic coordinates wrap, the index of the theta bin is taken
        modulo the number of heading bins
        """
        array=(state.array() if hasattr(state,'array') else np.asarray(state,dtype=float))
        flat=np.zeros(self.dim,dtype=int)
        for i in range(self.dim):
            (a,b)=self.grid[i]
            x=float(array[i])
            if self.cyclic[i]:
                period=b-a
                x=a+np.mod(x-a,period)
            elif not(a<=x<b):
                return(None)
            flat[i]=min(int((x-a)/self.cell_size[i]),self.bins[i]-1)
        return(int(np.ravel_multi_index(flat,self.grid_shape)))

    def sample_motion(self,control=None,m=None):
        """One motion model step, propagates self.bel by the control

        PR box 2.6: the belief of every box is spread over m samples of
        p(x'|x_j,control) and accumulated into the boxes they land in;
        the result is normalized. self.bel is replaced by the prediction
        and returned.

        ## Attributes

        - control: passed to self.model.motion, a np.array for a
                   Kalman_filter-like model
        - m:  overrides self.m_samples
        """
        m=self.m_samples if m is None else int(m)
        bel_bar=np.zeros_like(self.bel)
        for j in np.nonzero(self.bel)[0]:
            if hasattr(self.model,'A'): # kalman filter model
                mean=self.model.A @ self.centers[j] + self.model.B @ control
                sample=(self.rng.multivariate_normal(mean,self.model.R) if self.rng is not None
                        else multivariate_normal.rvs(mean,self.model.R))
            else:
                sample=self.model.motion.sample(self.pose(j),control)
            k=self.index(sample)
            if k is not None:
                bel_bar[k]+=self.bel[j]/m
        summ=np.sum(bel_bar)
        if summ==0:
            warnings.warn("sum=0, the motion model moved all the belief out of the grid",UserWarning)
            return(self.bel)
        self.bel=bel_bar/summ
        return(self.bel)

    def z_prob(self,state,z):
        """Measurement likelihood p(z|state) of a single state

        dispatches on the model as Particle_filter does:
        self.model.sensor.z_prob(state,z,phi,self.model) for an
        environment, N(z; C @ state, Q) for a Kalman_filter-like model.
        The bearing phi is taken from the measurement when it carries
        one, an environment ray needs a pose object, so a box center is
        wrapped into a Pose_theta the way pose() does it
        """
        if hasattr(self.model,'A'): # kalman filter model
            return(multivariate_normal.pdf(z,self.model.C @ state,self.model.Q))
        (z_d,phi,s)=nail101.interface.z_phi_sig(z)
        return(self.model.sensor.z_prob(nail101.interface.Pose_theta(*state),z_d,phi,self.model))

    def measurement(self,z):
        """One sensor model step, multiplies self.bel by p(z|x_i) and normalizes

        self.bel is replaced by the posterior and returned; if no box
        supports the measurement the belief is left unchanged.

        ## Attributes

        - z: measurement, the format depends on the model
        """
        likelihood=np.array([self.z_prob(self.centers[i],z) for i in range(len(self.bel))])
        bel_t=likelihood*self.bel
        summ=np.sum(bel_t)
        if summ==0:
            warnings.warn("sum=0, no normalization",UserWarning)
            return(self.bel)
        self.bel=bel_t/summ
        return(self.bel)

    def step(self,control=None,measurement=None):
        """One filter step: motion model followed by a sensor update

        a None control skips the prediction, a None measurement skips the
        update, as in Kalman_filter.step; returns the updated self.bel

        ## Attributes

        - control:   passed to sample_motion
        - measurement: passed to measurement()
        """
        if control is not None:
            self.sample_motion(control)
        if measurement is not None:
            self.measurement(measurement)
        return(self.bel)

    def max_pose(self):
        """Center of the most probable box, the estimate of the state"""
        return(self.pose(int(np.argmax(self.bel))))

class Kalman_filter:
    """ Kalman filter model

        ###    Attributes

        - A : pose to pose transition matrix
        - B : controls to pose transition matrix
        - C : pose to measurement transition matrix
        - R : motion covariance matrix
        - Q : measurement covariance matrix, accepted as a matrix, as a
              vector of variances (interpreted as a diagonal matrix) or -
              for a single measurement component - as a single variance

    """
    def __init__(self,coordinates,A,B,C,R,Q):
        self.pose_coordinates=coordinates
        self.z_coordinates=None
        self.A=A
        self.B=B
        self.C=C
        self.R=R
        self.Q=Q
    def _z_covariance(self, z_dim):
        """measurement covariance self.Q normalized to a (z_dim, z_dim) matrix

        accepts Q as a matrix, as a vector of variances (diagonal matrix)
        and, for a single measurement component, as a single variance
        in any shape, a scalar included
        """
        Q=np.asarray(self.Q, dtype=float)
        if Q.ndim==0:
            Q=Q.reshape(1,1)
        elif Q.ndim==1:
            Q=np.diag(Q) if len(Q)>1 else Q.reshape(1,1)
        if Q.shape==(1,1) and z_dim>1:
            Q=Q.item()*np.eye(z_dim)
        if Q.shape!=(z_dim,z_dim):
            raise ValueError(f"Q of shape {Q.shape} does not match a measurement of {z_dim} components")
        return(Q)
    def step(self,mean, sigma, control=None, measurement=None):
        """One kalman step

        a None control skips the prediction, a None measurement skips the update

        ## Attributes

        - mean, sigma: current belief, np.array and np.2darray
        - control: np.array or None
        - measurement: np.array or None

        """
        if control is None:
            (mean_bar, sigma_bar)=  (mean, sigma)
        else:
            mean_bar= self.A @ mean + self.B @ control
            sigma_bar= self.A @ sigma @ self.A.T + self.R
        if measurement is None:
            return(mean_bar, sigma_bar)
        z=np.atleast_1d(np.asarray(measurement, dtype=float))
        C=np.atleast_2d(np.asarray(self.C, dtype=float))
        Q=self._z_covariance(len(z))
        if C.shape[0]!=len(z):
            raise ValueError(f"C with {C.shape[0]} rows does not match a measurement of {len(z)} components")
        K=sigma_bar @ C.T @  np.linalg.inv(C @ sigma_bar @ C.T + Q)
        mean_t = mean_bar + K @ (z - C @ mean_bar)
        sigma_t = (np.eye(len(self.A))- K @ C) @ sigma_bar
        return(mean_t, sigma_t)
    def sample_motion(self,pose, control):
        """One kalman step motion sampling
        
        ## Attributes

        -pose,  control: np.array
        
        
        """
        mean_bar= self.A @ pose + self.B @ control
        sigma_bar= self.R
        return(multivariate_normal.rvs(mean_bar,sigma_bar))

    def z_prob(self,mean, measurement):
        """Probability density of the measurement given the state mean

        computes p(measurement | mean) = N(measurement; C @ mean, Q),
        the observation likelihood at a single state - the belief
        covariance does not enter, the uncertainty is the observation
        noise Q only; used to weight particles, a state sample is
        passed as mean

        ## Attributes

        - mean: state, np.array
        - measurement: np.array

        """
        return(multivariate_normal.pdf(measurement,self.C @ mean, self.Q))
    
def demo_kalman_model():
    """Returns a demo model from the Probabilistics robotics book
    
    ## no attibutes
    
    """
    
    coordinates=np.array(['x','y','dx','dy'])
    A=np.array([
        [1,0,1,0], 
        [0,1,0,1],
        [0,0,1,0],
        [0,0,0,1]
    ])
    # just a guess
    s2=1 #sigma square
    corel=s2/2*0.99
    # motion noise BB^T # but not positive semidef., x= dx t
    R=np.array([
        [s2/4,0,corel,0], 
        [0,s2/4,0,corel],
        [corel,0,s2,0],
        [0,corel,0,s2]
    ])
    # from controls to state
    B=np.array([
        [1/2,0], 
        [0,1/2],
        [1,0],
        [0,1]
    ])
    # observation model
    C=np.array([
        [1,0,0,0], 
        [0,1,0,0],
    ])
    # observation noise
    Q=np.array([
        [1,0],
        [0,1]
    ])
    return(Kalman_filter(coordinates,A,B,C,R,Q))

class Particle_filter():
    """Particle filter
    
    gauss: (mean,variance) of the initial distribution
           None for uniform distribution
    """

    def __init__(self, n_particles:int, model,init_var=1,gauss=None):
        if gauss is not None:
            if hasattr(model,'A'): # kalman filter model
                self.y_set=[x for x in multivariate_normal.rvs(gauss[0], gauss[1],n_particles)]
            elif hasattr(model,'bounds'): # kalman filter model
                candidates=[x for x in multivariate_normal.rvs(gauss[0], gauss[1],n_particles)]
                self.y_set=[nail101.interface.Pose_theta(*x) for x in candidates]
        elif  hasattr(model,'A'): # kalman filter model
            dim=model.A.shape[0]
            self.y_set=[x for x in multivariate_normal.rvs(np.zeros(dim), init_var* np.eye(dim),n_particles)]
        elif hasattr(model,'bounds'): # environment
            (x_min, y_min, x_max, y_max)=model.bounds
            x_set=np.random.uniform(x_min, x_max,size=n_particles)
            y_set=np.random.uniform(y_min, y_max,size=n_particles)
            theta_set=np.random.uniform(-np.pi, np.pi,size=n_particles)
            candidates=zip(x_set,y_set,theta_set)
            self.y_set=[nail101.interface.Pose_theta(*x) for x in candidates]
        self.y_bar=self.y_set
        self.particles=n_particles
        self.model=model
        self.y_w=[1.0/self.particles for i in range(self.particles)]

    def motion(self, control, update=False):
        """Moves all particles by the control
        
        
        ! should be followed by self.measurement() or the update should be set to True
        
        """
        if  hasattr(self.model,'A'): # kalman filter model
            self.y_bar=[self.model.sample_motion(pose,control.array()) for pose in self.y_set]
        elif hasattr(self.model,'bounds'): # environment
            self.y_bar=[self.model.motion.sample(pose,control) for pose in self.y_set]
        if update:
            self.y_set=self.y_bar

    def measurement(self, z, resamp=True):
        """Weights all particles by the measurement likelihood
        
        expects self.y_bar the result of the motion sampling
        
        """

        if  hasattr(self.model,'A'): # kalman filter model
            y_w=[self.model.z_prob(pose,z) for pose in self.y_bar]
#            y_w=[self.model.z_prob(pose,z,self.model) for pose in self.y_bar]
        elif hasattr(self.model,'bounds'): # environment
            (z_r,z_phi,z_sig)=nail101.interface.z_phi_sig(z)
            y_w=[self.model.sensor.z_prob(pose,z_r,z_phi,self.model) for pose in self.y_bar]

        self.y_w=np.nan_to_num(self.y_w, copy=True, nan=0.0)
        summ=np.sum(y_w)
        if summ>0:
            self.y_w=y_w/summ
        else:
            self.y_w=[1.0/self.particles for i in range(self.particles)]
            warnings.warn("sum=0, no normalization", UserWarning)

        if resamp:
            self.resample()
#     def measurement(self, z, resamp=True):
#         """Weights all particles by the measurement likelihood
        
#         expects self.y_bar the result of the motion sampling
        
#         """

#         if  hasattr(self.model,'A'): # kalman filter model
#             y_w=[self.model.z_prob(pose,z) for pose in self.y_bar]
# #            y_w=[self.model.z_prob(pose,z,self.model) for pose in self.y_bar]
#         elif hasattr(self.model,'bounds'): # environment
#             (z_d,z_phi,s)=nail101.interface.z_phi_sig(z)
#             y_w=[self.model.sensor.z_prob(pose,z_d,z_phi,self.model) for pose in self.y_bar]

#         self.y_w=np.nan_to_num(self.y_w, copy=True, nan=0.0)
#         summ=np.sum(y_w)
#         if summ>0:
#             self.y_w=y_w/summ
#         else:
#             self.y_w=[1.0/self.particles for i in range(self.particles)]
#             warnings.warn("sum=0, no normalization", UserWarning)

#         if resamp:
#             self.resample()
    def resample(self):
        """Resamples the particles, sets weights to uniform
        
        resamples particles from y_bar weighted by y_w to y_set and re-sets the weights.
        
        """

        rng=np.random.default_rng()
        self.y_set=rng.choice(self.y_bar, replace=True, p=self.y_w,size=self.particles)
        self.y_w=[1.0/self.particles for i in range(self.particles)]
        self.y_bar=self.y_set
        