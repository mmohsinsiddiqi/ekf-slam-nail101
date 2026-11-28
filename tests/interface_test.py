import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal
EPSILON=0.001
#from nail101 import filters, interface
import nail101.environment
import nail101.interface
#from nail101.interface import *
import nail101.filters
from scipy.stats import norm,expon,multivariate_normal

#from nail101.filters import Particle_filter

def test_first():
    assert(1==1)


def my_plot2(y_set, y_w=None,z=None):
    mean_x=np.mean([p.x for p in y_set])
    mean_y=np.mean([p.y for p in y_set])
    plt.figure(figsize=(6, 2))
    plt.scatter([a.x for a in y_set],[a.y for a in y_set],s=y_w)
    if z is not None:
        plt.scatter(z[0],z[1],color='red')
    plt.scatter(mean_x,mean_y,color='green')
#    plt.scatter(means[0],means[1],color='green')




env=nail101.environment.demo_book_dots()

pf=nail101.filters.Particle_filter(10, env)
sensor=nail101.interface.Sensor_range(np.pi/15,500)
pf.model.sensor=sensor
control=nail101.interface.Control_velocity(10,2)
pf.motion(control,update=True)
#my_plot2(pf.y_set)
#plt.show()

z=pf.model.sense(2.0106192982974678)
#mm=[pf.model.sensor.z_prob(pose,z,pf.model) for pose in pf.y_bar]
#print(mm[:3])
print(sensor.z_prob(pf.model.robot,z,pf.model))

#pf.measurement(z)
#print(pf.y_w)
