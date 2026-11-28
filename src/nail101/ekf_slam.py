import nail101.filters
import nail101.interface
import warnings
import numpy as np

class Ekf_slam(object):
    '''EKF SLAM (with kalman motion)

    basic version of EKF SLAM, without velocity motion

    methods update self.mean, self.sigma - they do not return a value
    '''

    def __init__(self, N_OBS=7,INFTY=10**10, env=None, Q=np.diag([100,0.1,0.01]),kf=None):
        self.mean=np.hstack([np.array([0.0]* (3 * N_OBS +3))])
        self.sigma=np.diag(np.hstack([[0,0,0], np.array([INFTY]* (3 * N_OBS ),dtype=float)]))
        self.observed=np.array([False]* (N_OBS ))
        self.Q=Q
        self.kf=kf
        self.env=env
        self.N=3*N_OBS

    def motion(self, control):
        '''
        Motion processing

        - control depends on the env.motion model, 

            - Motion_xy takes an array of length 3 [x,y,0]

            - Motion_velocity takes nail101.intefrace.Control_velocity(v,omega)

        '''

        (mean3,sigma3)=self.env.motion.ekf( self.mean[:3], self.sigma[:3,:3], control)
        self.mean= self.mean + (mean3 - self.mean[:3])@ self.f_x()
        self.sigma= self.sigma + self.f_x().T @ (sigma3- self.sigma[:3,:3]) @ self.f_x()
        return(self.mean, self.sigma)


    def motion_kf(self, control):
        if self.kf is None:
            warnings.warn("Kalman filter not defined", UserWarning)
            return()
        (mean3,sigma3)=self.kf.step(self.mean[:3], self.sigma[:3,:3],np.array(control.array()))
        self.mean= self.mean + (mean3 - self.mean[:3])@ self.f_x()
        self.sigma= self.sigma + self.f_x().T @ (sigma3- self.sigma[:3,:3]) @ self.f_x()
        return(self.mean, self.sigma)




    def initialize_feature(self,z,mu=None):
        '''feature initialize

        the feature position triangulated from the robot pose mu and the
        measurement z=(r,phi,s), Probabilistic Robotics p.190
        '''

        if mu is None: mu=self.mean[:3]
        (r,phi,s)=z
        x=mu[0]+ r * np.cos(phi+mu[2])
        y=mu[1]+ r * np.sin(phi+mu[2])
        return((x,y,s))

    def initialize_feature_covariance(self,j,z,mu=None):
        '''the covariance of a feature at the moment it is first observed

        The measurement determines the feature position through the robot
        pose, x_j = f(x_r, z), so the uncertainty of the estimate is the
        uncertainty of what it was calculated from (Probabilistic Robotics
        p.190). With A the Jacobian of f w.r.t. the robot pose x_r and B
        the Jacobian w.r.t. the measurement z

            Sigma_jj = A Sigma_rr A^T + B Q B^T
            Sigma_rj = Sigma_rr A^T

        the second line keeps the joint covariance consistent: a robot
        pose uncertainty at the moment of initialization moves the
        landmark estimate with it. It is 0 for the first landmark of the
        map frame, whose anchor pose is taken as certain, and non-zero
        once the robot pose has become uncertain by moving. What makes
        the estimate usable at once is the first line, a finite Sigma_jj;
        leaving it at INFTY instead makes the filter buy the landmark by
        moving the robot, and requires a second measurement purely to
        initialize.
        '''

        if mu is None: mu=self.mean[:3]
        (r,phi,s)=z
        (c,si)=(np.cos(phi+mu[2]),np.sin(phi+mu[2]))
        A=np.array([[1,0,-r*si], [0,1,r*c], [0,0,0]])
        B=np.array([[c,-r*si,0], [si,r*c,0], [0,0,1]])
        sigma_rr=self.sigma[:3,:3]
        k=3+3*j
        self.sigma[k:k+3,k:k+3]=A @ sigma_rr @ A.T + B @ self.Q @ B.T
        sigma_rj=sigma_rr @ A.T
        self.sigma[:3,k:k+3]=sigma_rj
        self.sigma[k:k+3,:3]=sigma_rj.T

    def f_xj(self,j):
        upper=np.hstack([np.eye(3), np.zeros((3,self.N))])
        lower=np.hstack([np.zeros((3,3*j+3)),np.eye(3), np.zeros((3,self.N-3*j-3))])
        return(np.vstack([upper,lower]))

    def f_x(self):
        return(np.hstack([np.eye(3), np.zeros((3,self.N))]))

    def f_j(self,j):
        return(np.hstack([np.zeros((3,3*j+3)),np.eye(3), np.zeros((3,self.N-3*j-3))]))

    def correspondence(self,sig):
        """Slot index j of the landmark whose signature matches sig.

        The signature is a real number, so it can no longer be used as an
        index directly - the feature is searched in env.map by signature
        tolerance and its position in the map is returned as the slot index.

        Returns None if no feature with this signature is found.
        """
        if self.env is None or getattr(self.env,'map',None) is None:
            return(None)
        for (j,f) in enumerate(self.env.map):
            if f.signature is not None and abs(f.signature-sig)<nail101.interface.EPSILON:
                return(j)
        return(None)

    def measurement(self, measurements=None):
        """EKF SLAM measurement processing

        """
        for z in measurements:
            if z[2]==None:
               continue
            j=self.correspondence(z[2])
            if j is None or j>=self.N//3: # unknown signature or out of the reserved slots
               continue
            if not self.observed[j]:
                self.mean=self.mean+ self.initialize_feature(z,self.mean[:3])@ self.f_j(j)
                self.initialize_feature_covariance(j,z,self.mean[:3])
                self.observed[j]=True
                continue # the measurement is used up by the initialization, applying it again would count it twice
            dx=self.mean[3+j*3]-self.mean[0]
            dy=self.mean[3+j*3+1]-self.mean[1]
            q_r=np.sqrt((dx)**2+(dy)**2)
            z_dir=nail101.interface.fix_pi(np.arctan2(dy,dx)-self.mean[2])
            z_hat=np.array([q_r,z_dir,z[2]])
            Hm=np.array([[-dx/q_r,-dy/q_r,0 ],
                        [dy/(q_r*q_r),-dx/(q_r*q_r),-1 ],
                       [0,0,0]])
            H2=np.array([[-dx/q_r,-dy/q_r,0 ],
                        [dy/(q_r*q_r),-dx/(q_r*q_r),0 ],
                       [0,0,-1]])
            if not self.observed[j]:
                self.observed[j]=True
#        My guess the initial covariance on Hmj should be: (Hmj)**-1T (Hx SigmaX Hx^T+Qt) (Hmj)**-1.
#                H_inv=np.linalg.inv(-H2)
#                S=Hm @ self.sigma @ Hm.T + self.Q
#                self.sigma+=self.f_j(j).T @ (H_inv.T @ S @ H_inv) @ self.f_j(j)
            else:
                H=np.hstack([Hm, -H2]) @ self.f_xj(j)
                S=H @ self.sigma @ H.T + self.Q
                K=self.sigma @ H.T @  np.linalg.inv(S)
                innovation=np.array(z-z_hat)
                innovation[1]=nail101.interface.fix_pi(innovation[1]) # the bearing residual across the -pi,pi cut
                mean_t = self.mean + K @ innovation
                mean_t[2]=nail101.interface.fix_pi(mean_t[2])  
                sigma_t = (np.eye(3+self.N)- K @ H) @ self.sigma
                self.mean=mean_t
                self.sigma=sigma_t
        return(self.mean, self.sigma)




