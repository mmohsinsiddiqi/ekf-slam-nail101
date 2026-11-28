#!/usr/bin/env python3
"""Classes for simulation of the robot environment

    ## Classes

    - Feature
    - Environment

"""

from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
import scipy as sc
import warnings
import shapely as sh
from shapely.ops import nearest_points
import nail101.interface
import math

from shapely.plotting import plot_polygon, plot_points, plot_line


class Feature:
    """Map feature: shapely shape with a signature

    The signature is a real number identifying the feature.
    """
    def __init__(self,shape,signature=None):
        self.shape=shape
        self.signature=signature

class Environment:
    """Enviroment simulator - usually hidden for the robot (user)"""
    def __init__(self, pose, motion_model, sensor_model, obstackles, robot_r=0.5, bounds=None,allow_true_pose=0,allow_signatures=False):
        self.robot = pose
        self.sensor = sensor_model
        self.map= obstackles
        self.allow_true_pose=allow_true_pose
        self.allow_signatures=allow_signatures
        self.motion=motion_model
        self.robot_r=robot_r
        self.bounds=bounds
        
    def set_pose(self, pose):
        """Set new pose"""
        old_pose=self.robot
        self.robot=pose
        return(old_pose)
    
    def move_m(self, control):
        pose=self.motion.sample_motion(self.robot,control)
        return(self.robot)

    def move(self, control, t=1):
        """Sample motion model
        
        
        If bumps into an obstacke or map bounds, the motion is NOT performed and user warning is thrown.
        """
        return(self.sample_motion(control,t))

    def sample_motion(self, control, t=1):
        """Sample motion model
        
        
        If bumps into an obstacke or map bounds, the motion is NOT performed and user warning is thrown.
        """
        pose=self.motion.sample(self.robot,control,t) 
        if self.map != None:
            pose_xy=sh.Point(pose.x,pose.y)
            pose_orig=sh.Point(self.robot.x,self.robot.y)
            distance=sh.distance(pose_orig,pose_xy )
            distance_orig=distance
            for feature in self.map:
                poly=feature.shape
                if sh.crosses(sh.LineString((pose_orig,pose_xy)), poly.buffer(self.robot_r)):
                        sect=sh.intersection(sh.LineString((pose_orig,pose_xy)), poly.buffer(self.robot_r),grid_size=0.1) #grid_size=1
                        dist=sh.distance(pose_xy, sect)
                        if dist<distance:
                            distance=dist
                            sect_hit=sect
            (eb,rr)=(self.bounds, self.robot_r)
            is_inside=((pose.x>eb[0]-rr) and (pose.x<eb[2]+rr) and (pose.y>eb[1]-rr) and (pose.y<eb[3]+rr))
            if (distance==distance_orig) and is_inside:           
                self.robot=pose 
            else:      # in case of a bump, robot does not move at all 
#                pose_hit=  nearest_points(poly, pose_orig)[0]
#                (self.robot.x,self.robot.y)=(pose_hit.x, pose_hit.y)
                warnings.warn("Bump - the robot hitted an obstacke and bounced", UserWarning)
        else:
            self.robot=pose   
            print('here')
        return(self.robot)
    
    def get_pose(self):
        """Get true pose if allowed"""
        if self.allow_true_pose:
            return(self.robot)
        else:
            return(None)

    def ray(self, phi=0, pose_theta=None):
        if pose_theta is None:
            pose_theta=self.robot
        r=self.sensor.max_range
        distance=r
        signature=None
        pose=sh.Point(pose_theta.x,pose_theta.y)
        theta = pose_theta.theta if hasattr(pose_theta,"theta") else 0 
        theta_phi=nail101.interface.fix_pi(theta+phi)
#        theta_phi=fix_pi(theta+phi)


        dir_point=sh.Point(pose.x+r*np.cos(theta+phi), pose.y+r*np.sin(theta+phi))
#        dir_point=sh.Point(pose.x-r*np.sin(theta+phi), pose.y+r*np.cos(theta+phi))
        for feature in self.map:
            poly=feature.shape
            if sh.crosses(sh.LineString((pose, dir_point)), poly):
                        sect=sh.intersection(sh.LineString((pose, dir_point)), poly,grid_size=0.1) #grid_size=1
                        dist=sh.distance(pose, sect)
                        if dist<distance:
                            distance=dist
                            signature=feature.signature
        if self.allow_signatures:
            return((distance,signature))
        else:
            return((distance,None))
    
    def sense(self, phi=0):
        """Mesures the distance and signature in the direction of the current robot heading 
        
        Returns
        -------

        (r,phi,signature)
        
        """
        ray=self.ray(phi)
        sample=self.sensor.sample(ray)
        return(sample[0],phi,sample[1])

        
    def sense_round(self):
        "Returns a list of tripples: (distance, angle, signature) based on inner sensor step"
        senses=[]
        for phi in np.arange(-np.pi,np.pi, self.sensor.step):
           sense=self.sensor.sample(self.ray(phi))
           senses.append([sense[0],phi,sense[1]])
        return(senses)
        
    def ray_pose_old(self, pose, phi=0):
        r=self.sensor.max_range
        distance=r
        signature=None
        pose_xy=sh.Point(pose.x,pose.y)
        theta = pose.theta if hasattr(pose,"theta") else 0 
        dir_point=sh.Point(pose.x+r*np.sin(theta+phi), pose.y-r*np.cos(theta+phi))
        for feature in self.map:
            poly=feature.shape
            if sh.crosses(sh.LineString((pose_xy, dir_point)), poly):
                        sect=sh.intersection(sh.LineString((pose_xy, dir_point)), poly,grid_size=0.1) #grid_size=1
                        dist=sh.distance(pose_xy, sect)
                        if dist<distance:
                            distance=dist
                            signature=feature.signature
        return((distance,signature))
    
    def plot_surrounding(self,class_pose, sense=False, figsize=(6, 2.8)):
        "Plots the pose and +-self.sensor.max_range arround"

        plt.subplots(figsize=figsize)

        pose=sh.Point(class_pose.x, class_pose.y)
        max_range=self.sensor.max_range
    #    pose=sh.Point(self.robot.x,self.robot.y)
        for feature in self.map:
            poly=feature.shape
            if (poly.geom_type=='Polygon' and poly.dwithin(pose,max_range)):
                if type(poly)==sh.geometry.polygon.Polygon:
                    plot_polygon(poly)
                if type(poly)==sh.geometry.polygon.Point:
                    plot_points(poly)
                if sense:
                    for theta in np.arange(-np.pi,np.pi, self.sensor.step/10):
                        if sh.crosses(sh.LineString((pose, nail101.interface.to_angle(pose,theta,max_range))), poly):
                            sect=sh.intersection(sh.LineString((pose, nail101.interface.to_angle(pose,theta,max_range))), poly,grid_size=0.1) #grid_size=1
                            #plot_line(sect,color='green')
                            plot_points(sh.Point(nail101.interface.to_angle(pose,theta,sh.distance(pose, sect))),color='orange')
        #                print(feature.signature)
                    plot_points(pose,color='red')
        plt.xlim(-max_range+pose.x,pose.x+max_range)
        plt.ylim(-max_range+pose.y,max_range+pose.y)
        plt.title('True map')
        

def demo_environment():
    "Demo environment with features not returning their signatures"
    p1=sh.Polygon(((-3., 3.),  (-1.5, 2.), (-3., 5.5), (-3., 3.)))
    p2=sh.Polygon(((6., 6.), (2., 6.), (3., 5), (3., 2.), (6., 6.)))
    p3=sh.Polygon(((16., -6.), (12., 6.), (13., 7), (13., 9.), (16., -6.)))
    p4=sh.Polygon(((-6., -6.), (-2., -6.), (-3., -5), (-3., -2.), (-6., -6.)))
    my_map = [Feature(p1,1.5),Feature(p2,2.5),Feature(p3,3.5),Feature(p4,4.5)]
    sensor=nail101.interface.Sensor_range(step=np.pi/20,max_range=15,z_hit=0.55, sigma_hit=0.9, z_short=0.25, lambda_short=4, z_max=0.02, z_rand=0.18)
    model=nail101.interface.Motion_velocity(0.0001,0.,0.0,0.1,0.0,0)
    my_env=Environment(nail101.interface.Pose_theta(5,1,0),model,sensor, my_map,1,sh.bounds(sh.MultiPolygon([p1,p2,p3,p4])),allow_true_pose=1,allow_signatures=True)
    return(my_env)
    
# def demo_localization1():
#     "Demo environment with obstackles that provide their signatures"
#     p1=sh.Polygon(((-3., 3.),  (-1.5, 2.), (-3., 5.5), (-3., 3.)))
#     p2=sh.Polygon(((6., 6.), (2., 6.), (3., 5), (3., 2.), (6., 6.)))
#     p3=sh.Polygon(((16., -6.), (12., 6.), (13., 7), (13., 9.), (16., -6.)))
#     p4=sh.Polygon(((-6., -6.), (-2., -6.), (-3., -5), (-3., -2.), (-6., -6.)))
#     my_map = [Feature(p1,1),Feature(p2,2),Feature(p3,3),Feature(p4,4)]
#     sensor=nail101.interface.Sensor_range(step=np.pi/20,max_range=15,z_hit=0.55, sigma_hit=0.9, z_short=0.25, lambda_short=4, z_max=0.02, z_rand=0.18)
#     model=nail101.interface.Motion_velocity(0.0001,0.,0.0,0.1,0.0,0)
#     my_env=Environment(nail101.interface.Pose_theta(5,1,0),model,sensor, my_map,1,sh.bounds(sh.MultiPolygon([p1,p2,p3,p4])),0,True)
#     return(my_env)


def demo_localization_dots():
    """Demo environment for localization with small circular obstackles and velocity motion model

    in moodle task: Markov localization in the nail101 environment
    
    recommended velocity v=50
    the sensor standard deviation is $\sigma_hit=1000$ 
    """
    buffer_size=5
    ba=200 # buffer arround
    points=[(5., 0.), (305., 0.), (605., 0),(5., 450.), (305., 450.), (605., 450)]
    my_map=[Feature(sh.Point(k).buffer(buffer_size),l) for (k,l) in zip(points, [i+0.5 for i in range(len(points))])]
    sensor=nail101.interface.Sensor_range(np.pi/100,500,sigma_hit=1000)
    model=nail101.interface.Motion_velocity(0.001,0.,0.0,0.1,0.0,0)
    (xm,ym,xa,ya)=sh.bounds(sh.Polygon(points))

    my_env=Environment(nail101.interface.Pose_theta(127,333,0),model,sensor, my_map,1,
                       (xm-ba,ym-ba,xa+ba,ya+ba),allow_true_pose=False,allow_signatures=True)
    return(my_env)
    
def demo_book_dots():
    """Demo environment for localization with small circular obstackles and xy motion model
    
    used in moodle tutorial: EKF SLAM - steps that may help

    recommended velocity x_dot,y_dot=35
    """
    buffer_size=5
    points=[(5., 0.), (305., 0.), (605., 0),(5., 450.), (305., 450.), (605., 450)]
    my_map=[Feature(sh.Point(k).buffer(buffer_size),l) for (k,l) in zip(points, [i+0.5 for i in range(len(points))])]
    sensor=nail101.interface.Sensor_range(np.pi/100,500,z_hit=0.7, sigma_hit=64, z_short=0.1, lambda_short=0.1, z_max=0.15, z_rand=0.05)
    model=nail101.interface.Motion_xy(A=np.eye(3),B=np.array([[1,0,0],[0,1,0]]).T,R=np.diag([1,1,0]))
    my_env=Environment(nail101.interface.Pose_theta(150,150,0),model,sensor, my_map,1,sh.bounds(sh.Polygon(points)),allow_true_pose=False,allow_signatures=True)
    return(my_env)
    
def demo_SLAM_xy():
    """Demo environment for localization with small circular obstackles and xy motion model
    
    used in moodle tutorial: EKF SLAM - steps that may help

    recommended velocity x_dot,y_dot=35
    """
    buffer_size=5
    points=[(5., 0.), (305., 0.), (605., 0),(5., 450.), (305., 450.), (605., 450)]
    my_map=[Feature(sh.Point(k).buffer(buffer_size),l) for (k,l) in zip(points, [i+0.5 for i in range(len(points))])]
    sensor=nail101.interface.Sensor_range(np.pi/100,500,z_hit=1, sigma_hit=64, z_short=0, lambda_short=0.1, z_max=0, z_rand=0.0)
    model=nail101.interface.Motion_xy(A=np.eye(3),B=np.array([[1,0,0],[0,1,0]]).T,R=np.diag([0,0,0]))
    my_env=Environment(nail101.interface.Pose_theta(150,150,0),model,sensor, my_map,1,sh.bounds(sh.Polygon(points)),allow_true_pose=False,allow_signatures=True)
    return(my_env)
    
    
def demo_SLAM():
    """Demo environment for localization with small circular obstackles and v,omega motion model
    
    used in moodle tutorial: EKF SLAM - steps that may help

    recommended velocity v=35, omega=0.1
    """
    buffer_size=5
    points=[(600., 125.), (125., 445.), (345., 643),(11., 450.), (147., 147.), (60., 450)]
    my_map=[Feature(sh.Point(k).buffer(buffer_size),l) for (k,l) in zip(points, [i+0.5 for i in range(len(points))])]
    sensor=nail101.interface.Sensor_range(np.pi/100,600,z_hit=0.7, sigma_hit=64, z_short=0.1, lambda_short=0.1, z_max=0.15, z_rand=0.05)
    model=nail101.interface.Motion_velocity(0.01,0.0,0.0,0.01,0.0,0)
    my_env=Environment(nail101.interface.Pose_theta(120,120,0),model,sensor, my_map,0.5,sh.bounds(sh.Polygon(points)),allow_true_pose=False,allow_signatures=True)
    return(my_env)
    
def demo_mapping():
    "Demo environment for mapping with small circular obstackles, true pose information .get_pose() is allowed"
    buffer_size=5
    points=[(600., 125.), (455., 445.), (345., 643),(11., 450.), (211., 411.), (600., 555),(10,10)]
    my_map=[Feature(sh.Point(k).buffer(buffer_size),l) for (k,l) in zip(points, [i+0.5 for i in range(len(points))])]
    sensor=nail101.interface.Sensor_range(np.pi/15,150)
    model=nail101.interface.Motion_velocity(0.0001,0.,0.0,0.1,0.0,0)
    my_env=Environment(nail101.interface.Pose_theta(50,50,0),model,sensor, my_map,0.5,sh.bounds(sh.Polygon(points)),allow_true_pose=True,allow_signatures=True)
    return(my_env)
