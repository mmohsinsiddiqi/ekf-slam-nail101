#!/usr/bin/env python3
"""Classes shared with the robot and the environment"""

from dataclasses import dataclass
import numpy as np
import shapely as sh
from scipy.stats import norm,expon,multivariate_normal
import pandas as pd
import matplotlib.pyplot as plt
import re
import argparse
EPSILON=0.1

def fix_pi(phi):
    """Returns the angle in the -np.pi, np.pi range"""
    return(phi-2*np.pi*np.round(phi/(2*np.pi)))

def z_phi_sig(z_phi_sig):
    """Normalizes a range measurement to the triple (z, phi, signature)

    Accepts what the range sensor and the environment produce, a
    (z, phi, signature) triple as returned by Environment.sense and
    Environment.sense_round, a (z, phi) pair, or a bare distance z;
    a missing phi defaults to 0 and a missing signature to None.
    """
    if isinstance(z_phi_sig,(tuple,list,np.ndarray)):
        if len(z_phi_sig)==3:
            (z,phi,s)=z_phi_sig
        elif len(z_phi_sig)==2:
            (z,phi)=z_phi_sig
            s=None
        elif len(z_phi_sig)==1:
            (z,phi,s)=(z_phi_sig[0],0,None)
        else:
            raise ValueError(f"measurement must be z, (z,phi) or (z,phi,signature), got {z_phi_sig}")
    else:
        (z,phi,s)=(z_phi_sig,0,None)
    return((z,phi,s))



def to_heading(x,theta,r):
    """Returns a line of lenght r and the direction theta """
    return sh.LineString([x,sh.Point(x.x+r*np.sin(theta), x.y-r*np.cos(theta))])

def to_angle(x,theta,r):
    """Returns a point in the specified direction and r """
    return sh.Point(x.x+r*np.sin(theta), x.y-r*np.cos(theta))

def cloud_to_dataframe(cloud):
    """Preprocessing of lidar points
    
    Attributes
    ----------
    
    - cloud
        - one time reading 'points' including the first and last bracket that is removed here

    Returns
    -------
    
    - points
        Pandas dataframe with columns x,y,z
    """

    gr=re.findall(r'\[\[(\S*), (\S*), (\S*)\], \[(\S*), (\S*), (\S*)\], \[(\S*), (\S*), (\S*)\]\]',
            cloud[1:-1])
    df=pd.DataFrame(gr,columns=['a{}'.format(i) for i in range(9)],dtype=float)
    con=np.concat([df[['a0','a1','a2']],df[['a3','a4','a5']],df[['a6','a7','a8']]], axis=0)#])
    points=pd.DataFrame(con,columns=['x','y','z'])
    return(points)


def plot_cloud(points,width=10,height=4,elev=20., azim=-80., roll=0., title=""):
    """Plotting point cloud data (recommended to select z>0 beforehand)

    Attributes
    ----------
    
    - points
        - panas dataframe with columns x,y,z
    
    - width=10,height=4,elev=30, azim=30, roll=15, title=""
        figure parameters

    Returns
    -------
    
    - fig
        figure with 3D plot
    """
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_subplot(projection='3d')
    ax.view_init(elev=elev, azim=azim, roll=roll)
    colors=[plt.colormaps['plasma'].colors[min(int(np.round(np.abs(i)*100)),230)] for i in points.z]
    ax.scatter(points.x,points.y,points.z,marker='.',color=colors)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_title('3D plot of lidar scan[{}]'.format(title))
    return(fig)


def to_floats(rows_of_tripplets, left_trim=1, right_trim=-1):
    """Lidar utility parsing controls to np.array of floats

    Attributes
    ----------
    
    - rows_of_tripplets
        - the string of controls from the lidar csv file
    
    - trims the left [ and the right ]

    Returns
    -------
    
    - controls
        the datafreme of tripplets x,y,z
    """
    def to_floats_one(tripple,left_trim=1, right_trim=-1):
        tr=tripple[left_trim:right_trim].split(",")
        return [float(f) for f in tr]
    tripple=to_floats_one(rows_of_tripplets.iloc[0])
    controls=[tripple]
    for i in range(1,len(rows_of_tripplets)):
        tripple=to_floats_one(rows_of_tripplets.iloc[i])
        #print(tripple)
        controls=np.append(controls, [tripple], axis=0)
    return controls

EARTH_RADIUS = 6_378_000 # meters
EARTH_CIRCUMFERENCE = 2 * np.pi * EARTH_RADIUS

def to_deg(coordinate):
    """Converts a coordinate to decimal degrees.

    Accepts a triplet [degrees, minutes, seconds] or a number already
    in decimal degrees.

    In a triplet, the sign of the degree component is applied to minutes
    and seconds, so southern/western coordinates can be written e.g. as
    [-33,52,0]. Decimal (float) minutes and seconds are allowed.
    """
    if not np.ndim(coordinate):
        return float(coordinate)
    d,m,s = (float(v) for v in coordinate)
    return abs(d) + abs(m)/60 + abs(s)/3600 if d >= 0 else -(abs(d) + abs(m)/60 + abs(s)/3600)

def gps_to_xy(longitude,latitude, origin=[0,0]):
    """Projects GPS coordinates to local Cartesian (x east, y north) in meters.

    Uses the equirectangular approximation around the origin: one degree of
    longitude spans EARTH_CIRCUMFERENCE/360 * cos(latitude_origin) meters,
    one degree of latitude spans EARTH_CIRCUMFERENCE/360 meters.

    Attributes
    ----------

    - longitude, latitude
        - triplet [degrees, minutes, seconds] or a number in decimal degrees

    - origin
        - [longitude, latitude] of the local origin; each coordinate is
          a triplet [degrees, minutes, seconds] or a number in decimal degrees

    Returns
    -------

    - xy
        np.array([x,y]) in meters, x = east, y = north

    Example
    -------
    gps_to_xy([14,24,13.495],[50,5,18.475], origin=[[14,24,15.307],[50,5,18.404]])
    gps_to_xy([14,24,13.495],[50,5,18.475], origin=[14.4042519, 50.0884456])
    gps_to_xy([14,24,13.495],[50,5,18.475], origin=[14.4042519,[50,5,18.404]])
    """
    lon = to_deg(longitude)
    lat = to_deg(latitude)
    lon_origin, lat_origin = (to_deg(c) for c in origin)
    meters_per_deg_lat = EARTH_CIRCUMFERENCE / 360
    meters_per_deg_lon = meters_per_deg_lat * np.cos(np.radians(lat_origin))
    return np.array([(lon - lon_origin) * meters_per_deg_lon,
                     (lat - lat_origin) * meters_per_deg_lat])

def read_parking_data(csvfile, origin=[0,0]):
    """Reads parking lot data from a csv file

    Attributes
    ----------

    - csvfile
        - path to the csv file with rows "latitude longitude" in decimal degrees
    - origin
        - gps coordinates of the origin [longitude, latitude], each a triplet
          [degrees, minutes, seconds] or a number in decimal degrees,
          the same format gps_to_xy accepts

    Returns
    -------

    - data
        np.array with columns x,y in meters (east, north) relative to origin

    Example
    -------

    origin=[14 + 24/60 + 15.307/3600, 50 + 5/60 + 18.404/3600]
    """
    with open(csvfile, 'r') as file:
        parking_data = np.array([list(map(float, line.split())) for line in file.readlines() if line.strip()])
    return(np.array([gps_to_xy(lon, lat, origin=origin) for lat, lon in parking_data]))

@dataclass
class Pose:
    """Pose base class
    
    ## Attributes
    
    - x:
    - y:
    """
    coordinates=['x','y']
    x:float
    y:float
    def array(self):
        return(np.array([self.x,self.y]))

@dataclass
class Pose_dx_dy (Pose):
    """Robot pose x,y and the coordinatewise velocities.
    
    ## Attributes
    
    - x,y : inherited from Pose
    - dx,dy : directional velocity
    """
    coordinates=['x','y','dx','dy']
    dx:float
    dy:float
    def array(self):
        return(np.array([self.x,self.y,self.dx,self.dy]))

@dataclass
class Pose_theta (Pose):
    """Robot pose x,y and the angular heading theta.
    
    ## Attributes

    - x,y : inherited from Pose
    - theta: heading
    """
    coordinates=['x','y','theta']
    theta:float
    def array(self):
        return(np.array([self.x,self.y,self.theta]))


@dataclass
class Control:
    """Parent class to other controls
"""

    def array(self):
        return(None)

@dataclass
class Control_xy(Control):
    """xy control
        
    ## Attributes
    
    - x: float
    - y: float
"""

    x: float
    y: float
    def array(self):
        return(np.array([self.x,self.y]))

@dataclass
class Control_velocity(Control):
    """velocity control
        
    ## Attributes
    
    - v: float
    - omega: float
"""

    v: float
    omega: float
    def array(self):
        return(np.array([self.v, self.omega]))

@dataclass
class Control_odometry(Control):
    """odometry control
        
    ## Attributes
    
    - d1,dt,d2: float

"""

    d1: float
    dt: float
    d2: float
    def array(self):
        return(np.array([self.d1, self.dt, self.d2]))

    def __init__(self, pose_old: Pose_theta, pose_new: Pose_theta):
        self.d1=np.arctan2(pose_new.y-pose_old.y, pose_new.x-pose_old.x)- pose_old.theta
        self.dt=np.sqrt((pose_new.x-pose_old.x)**2 + (pose_new.y-pose_old.y)**2 )
        self.d2=pose_new.theta -pose_old.theta-self.d1
class Sensor_range:
    """ Range sensor parameters
    
    ## Attributes

    - step, max_range,z_hit=1, sigma_hit=1, z_short=0, lambda_short=0, z_max=0, z_rand=0
    """
    def __init__(self, step, max_range,z_hit=1, sigma_hit=1, z_short=0, lambda_short=0.1, z_max=0, z_rand=0):
        self.step=step
        self.max_range=max_range
        (self.z_hit,self.z_short,self.z_max, self.z_rand)=(z_hit,z_short,z_max, z_rand)
        (self.sigma_hit, self.lambda_short)=(sigma_hit,lambda_short)

    def pose_from_z(self,z=None, x=0,y=0,phi0=0):
        """
        ### Attributes
        
        -:param z: np.array() range measurement

        -:params x,y: the coordinates of the hitted feature

        =:param phi0: the answer is unique for a given heading of the robot

        ### Returns

        - the robot coordinates calculated just from the measurement
        """
        return(x-z[0]*np.cos(z[1]-phi0),y-z[0]* np.sin(z[1]-phi0))

    def pose_from_zz(self,l1,l2,z1,z2,sign=1):
        """
        ### Attributes
        
        -:param l1,l2: np.array() x,y values of landmarks

        -:params z1,z2: measured distances to landmarks

        -sign: either +1 (theta1>theta2) or -1 ; select one of two symetric points

        ### Returns

        - (x,y) robot coordinates calculated just from the measurement
        """
        def dist(b1,b2):
            return(np.sqrt((b1[0]-b2[0])**2+(b1[1]-b2[1])**2))
        def cosine(d,z1,z2):
            return(np.arccos((-d**2+z1**2+z2**2)/(2*z1*z2)))
        d1=dist(l1,l2)
        z2angle=cosine(z2,z1,d1)
        l12angle=(np.arctan2(l2[1]-l1[1],l2[0]-l1[0]))
        return((l1[0]+z1*np.cos(sign*z2angle+l12angle),l1[1]+z1*np.sin(sign*z2angle+l12angle)))

    def ekf_known_correspondence(self,mean, sigma, measurements=None,Q=np.diag([1,0.1,0.01]),map=None):
        """EKF localization processing the list of measurements

        ### Attributes

        :param mean: robot pose mean - np.array [x,y,theta] or a Pose object
        :param sigma: matrix Sigma
        :param measurements: list of (z,theta,signature) where theta is the bearing relative to the robot heading

        Measurement whose bearing differs from the predicted one by more than gate
        (default 0.52) is skipped as an outlier. Returns (mean, sigma) or None
        if some correspondence is not unique.

        """
        gate=0.52
        if (len(Q)<1) or (map==None):
            return(None) # not implemented
        if hasattr(mean,'array'):
            mean = mean.array()
        (mean_t,sigma_t)=(np.array(mean,dtype=float),np.array(sigma,dtype=float))
        for z in measurements:
            if z[2]==None:
               continue
            c_i=[f for f in map if f.signature is not None and np.abs(f.signature-z[2])<EPSILON]
            if len(c_i)!=1:
                return(c_i) # correspondence not unique
            m_j=sh.centroid(c_i[0].shape)
            q_r=np.sqrt((m_j.x-mean_t[0])**2+(m_j.y-mean_t[1])**2)
            z_dir=fix_pi(np.arctan2(m_j.y-mean_t[1],m_j.x-mean_t[0])-mean_t[2])
            if(np.abs(fix_pi(z[1]-z_dir))>gate): continue # outlier - the measured bearing does not match the landmark
            z_hat=np.array([q_r,z_dir,c_i[0].signature])
            H=np.array([[-(m_j.x-mean_t[0])/q_r,-(m_j.y-mean_t[1])/q_r,0 ],
                        [(m_j.y-mean_t[1])/q_r/q_r,-(m_j.x-mean_t[0])/q_r/q_r,-1 ],
                       [0,0,0]])
            S=H @ sigma_t @ H.T + Q
            K=sigma_t @ H.T @  np.linalg.inv(S)
            K[:,2]=0 # the signature should not affect the state update
            y=np.array([z[0]-z_hat[0], fix_pi(z[1]-z_hat[1]), 0.])
            mean_t = mean_t + K @ y
            mean_t[2] = fix_pi(mean_t[2])
            sigma_t = (np.eye(3)- K @ H) @ sigma_t
        return(mean_t, sigma_t)


    def z_prob(self,pose, z, phi,env):
        """beam_range_finder_model from Probabilistics Robotics page 158

        ### Attributes

        -:param pose: robot pose the likelihood is evaluated at

        -:param z: measured distance

        -:param phi: direction of the beam relative to the robot heading

        -:param env: Environment providing ray(phi,pose), the true range

        ### Returns

        - p(z|pose), the likelihood of the measurement
        """
        z_max=self.max_range
        if z>z_max-EPSILON:
            return(1-self.z_short-self.z_rand)
        (z_star,signature)=env.ray(phi,pose)
        z_star=min(z_star,z_max)
        p_short= expon.pdf(z,0,self.lambda_short)/expon.cdf(z_star,0,self.lambda_short)
        if z_star< z_max:
            p_hit=  norm.pdf(z,z_star,self.sigma_hit)/norm.cdf(z_max,z_star,self.sigma_hit)
        else:
            p_hit=0
#            p_short=0.01
        p_max= (z==z_max)
        p_rand=1/z_max
        prob=np.dot([self.z_hit,self.z_short,self.z_max, self.z_rand],[p_hit,p_short,p_max, p_rand])
        return(prob)

    def z_array_prob(self,pose, z_array, env):
        """beam_range_finder_model for a list of [(z, phi)] from Probabilistics Robotics"""
        q=1
        for z_phi in z_array:
            (z,phi,s)=z_phi_sig(z_phi)
            p=self.z_prob(pose, z, phi, env)
            q=q*p
        return(q)
    
    def sample(self, z):
        """ Adds noise to the measurement z according max_range,z_hit, sigma_hit, z_short, lambda_short, z_max, z_rand
        """
        (z_star,signature)=z
        l=np.random.choice(['hit','short','max','random'], size=1, replace=True, 
                            p=[self.z_hit,self.z_short,self.z_max,self.z_rand])
        match l:
            case 'hit':
                if (z_star> self.max_range):
                    return((self.max_range,None))
                z=np.random.normal(z_star, self.sigma_hit)
                return(((z,signature) if (z>0) else (0,None)) if (z<self.max_range) else (self.max_range,None))
            case 'short':
                z=np.random.normal(z_star, self.sigma_hit)
                return((np.min([z, np.random.exponential(z_star/self.lambda_short)]),None))
            case 'max':
                return((self.max_range,None))
            case 'random':
                return((np.random.uniform(0, self.max_range),None))

@dataclass
class Sensor_xy():
    """Sensor of x,y coordinates"""
    sigma=np.eye(2)
    def sample(self,z):
        """Sample noise based on the measurement and self.sigma"""
        return(multivariate_normal(z, self.sigma))

class Z_xy:
    """Measurement class"""
    def __init__(self,m):
        self.coordinates=['x','y']
        self.value=m

class Motion_xy():
    """Motion model based on direct xy 'control'.

    Allows more dimensions in robot Pose like Pose_theta
    """
    
    def __init__(self,A=np.eye(2),B=np.eye(2),R=np.eye(2)/10):
        (self.A,self.B,self.R)=(A,B,R)

    def sample(self, pose:Pose,control:Control_xy,t:int=1):
#    def sample(self, pose,control,t:int=1):
        """Samples the motion

        """
        mean_bar= self.A @ pose.array() + self.B @ control.array()
        sigma_bar= self.R
        pose_array=multivariate_normal.rvs(mean_bar,sigma_bar)
        pose_type=type(pose)
        return(pose_type(*pose_array))
    
    def ekf(self,pose, sigma, control):
        """One kalman step motion

        named ekf for compatibility with the velocity model

        ## Attributes

        -pose,  control: np.array

        - sigma: matrix


        """
        mean_bar= self.A @ pose + self.B @ control
        sigma_bar= self.A @ sigma @ self.A.T + self.R
        return(mean_bar,sigma_bar)



        
class Motion_velocity:
    """Motion model based on forward and angular velocity control.

    Attributes
    ----------
    - alphas 1:6 as described in the Thurn & all: Probabilistic Robotics book.
    """

    def __init__(self,a1=0.001,a2=0.05,a3=0.0001,a4=0.1,a5=0,a6=0):
        (self.a1,self.a2,self.a3,self.a4,self.a5,self.a6)=(a1,a2,a3,a4,a5,a6)

    def sample(self,pose:Pose_theta, u:Control_velocity, t:int=1):
        """Samples the motion

        Attributes
        ----------
        
        - pose 
        	- Initial robot pose

        - u: 	control command

        - t 
        	Number of time steps

        Returns
        -------
        
        - Pose
            A new robot pose
        """

        v_hat=u.v* t + np.random.normal(0, self.a1*u.v*u.v + self.a2 * u.omega * u.omega)
        v_hat= v_hat if (v_hat * u.v > 0) else 0
        omega_var=self.a3*u.v*u.v + self.a4 * u.omega * u.omega
        omega_hat=u.omega if(omega_var<0.0001) else (u.omega + np.random.normal(0,omega_var ))
        omega_hat= omega_hat if (omega_hat * u.omega > EPSILON) else 0
        gama_var=self.a5*u.v*u.v + self.a6 * u.omega * u.omega
        gama_hat= 0 if(gama_var<0.0001) else np.random.normal(0, gama_var)
        if np.abs(omega_hat)>EPSILON:
            vo=(v_hat/ omega_hat)
            x_new= pose.x- vo * np.sin(pose.theta)+ vo * np.sin(pose.theta+omega_hat *t)
            y_new= pose.y+ vo * np.cos(pose.theta)- vo * np.cos(pose.theta+omega_hat *t)
            theta_new=pose.theta + omega_hat * t + gama_hat * t
            theta_new= fix_pi(theta_new)
        else:
            x_new= pose.x  + v_hat * np.cos(pose.theta)
            y_new= pose.y + v_hat * np.sin(pose.theta)
            theta_new=pose.theta
        return(Pose_theta(x_new, y_new, theta_new))

    def ekf(self, mean, sigma, u:Control_velocity=None,dt=1):
        """EKF motion model    """

        theta=mean[2]
        v=u.v
        o=u.omega
        M=np.array([[self.a1*v*v+self.a2*o*o,0],[0,self.a3*v*v+self.a4*o*o]])
        if np.abs(o)<0.0001 :
            mean_t = mean + np.array([v*np.cos(theta)*dt,v*np.sin(theta)*dt,0])
            V=np.array([[dt*np.cos(theta),0], [dt*np.sin(theta),0],[0,dt]])
            G=np.array([[1,0,0], [0,1,0],[0,0,1]])
        else:
            vo=v/o
            mean_t = mean + np.array([-vo*np.sin(theta)*dt+ vo *np.sin(theta+o*dt), vo*np.cos(theta)*dt- vo* np.cos(theta+o*dt),o*dt])
            V=np.array([[(-np.sin(theta)+ np.sin(theta+o*dt))/o,(v*(np.sin(theta)- np.sin(theta+o*dt)))/o/o+(v*(np.cos(theta+o*dt)))*dt/o],
                        [(np.cos(theta)- np.cos(theta+o*dt))/o,-(v*(np.cos(theta)- np.cos(theta+o*dt)))/o/o+(v*(np.sin(theta+o*dt)))*dt/o],
                        [0,dt]])
            G=np.array([[1,0,0], [0,1,0],[-vo*np.cos(theta)*dt+ vo* np.cos(theta+o*dt),o*dt,+vo*np.sin(theta)*dt- vo *np.sin(theta+o*dt),1]])
        sigma_t = G @ sigma @ G.T + V @ M @ V.T
        return(mean_t, sigma_t)



class Motion_odometry:
    """Motion model based on odometry 'control'.

    Attributes
    ----------
    - alphas 1:6 as described in the Thurn & all: Probabilistic Robotics book.
    """

    def __init__(self,a1=0.1,a2=0.1,a3=0,a4=0):
        (self.a1,self.a2,self.a3,self.a4)=(a1,a2,a3,a4)

    def sample(self,u:Control_odometry, pose:Pose_theta,t:int=1):
        """Samples the motion

        Attributes
        ----------
        
        - u: int  
        	control command

        - pose 
        	- Initial robot pose

        - t 
        	Number of time steps

        Returns
        -------
        
        - Pose
            A new robot pose
        """

        d1_hat= u.d1+np.random.normal(0, self.a1*u.d1*u.d1 + self.a2 * u.dt * u.dt)
        dt_hat= u.dt+np.random.normal(0, self.a3*u.dt*u.dt + self.a4 *u.d1*u.d1 + self.a4 *u.d2*u.d2 )
        dt_hat= dt_hat if (dt_hat * u.dt > 0) else 0
        d2_hat = u.d2 +np.random.normal(0, self.a1*u.d2*u.d2 + self.a2 * u.dt * u.dt)
        x_new=pose.x + dt_hat * np.cos(pose.theta + d1_hat)
        y_new=pose.y + dt_hat * np.sin(pose.theta + d1_hat)
        theta_new=pose.theta + d1_hat + d2_hat
        return(Pose_theta(x_new,y_new,theta_new))



def inplane_normals(pts, k=8):
    """Calculates in-plane (z=0) normals via k-NN 2D PCA, consistently oriented.

    Attributes
    ----------
    
    - pts: 
        2D array of points, each line is a point (x,y) in the plane  

    - k 
        Number of nearest neighbors to use for PCA

    Returns
    -------
    
    - normals:
        3D array of normals, each line is a normal (nx,ny) in the plane, consistently oriented, with unit length. The z-component is always 0.

    Example
    -------

    pcd_target.normals = o3d.utility.Vector3dVector(inplane_normals(scan_target))

    """
    n = len(pts)
    diff = pts[:, None, :] - pts[None, :, :]        # (n, n, 2)
    d2 = (diff ** 2).sum(-1)
    idx = np.argsort(d2, axis=1)[:, 1:k + 1]         # k nearest (skip self)
    normals = np.zeros((n, 2))
    for i in range(n):
        nb = pts[idx[i]]
        nb = nb - nb.mean(0)
        cov = nb.T @ nb
        w, v = np.linalg.eigh(cov)
        normals[i] = v[:, 0]                        # smallest-eigenvalue axis = normal
    # Consistent orientation: align each normal with its neighbours' normals.
    for i in range(n):
        ref = normals[idx[i]].sum(0)
        if np.dot(normals[i], ref) < 0:
            normals[i] = -normals[i]
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.column_stack([normals / norms, np.zeros(n)])


