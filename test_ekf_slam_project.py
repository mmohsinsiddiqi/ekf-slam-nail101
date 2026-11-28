
import numpy as np

from nail101.environment import demo_book_dots
from ekf_slam_project import EKFSLAM

np.random.seed(42)

# Initialize environment
env = demo_book_dots()

# Initial robot pose
initial_pose = [150, 150, 0]

# Measurement noise covariance
Q = np.diag([1.0, 0.001, 0.001])

# Initialize EKF-SLAM
slam = EKFSLAM(
    initial_pose=initial_pose,
    n_landmarks=6,
    motion=env.motion,
    Q=Q
)

print("EKF-SLAM initialized successfully")

# Initial landmark observations
measurements = [
    [100, 0, 0.5],
    [100, np.pi / 2, 1.5],
    [100, np.pi, 2.5]
]

slam.update(measurements)

print("\nInitial landmarks:")
print(slam.get_landmarks())

# Predict robot movement
control = [35, 0]

slam.predict(control)

print("\nPredicted robot pose:")
print(slam.get_robot_pose())

# Observe landmarks again
measurements = [
    [65, 0, 0.5],
    [
        np.sqrt(35**2 + 100**2),
        np.arctan2(100, -35),
        1.5
    ],
    [135, np.pi, 2.5]
]

slam.update(measurements)

slam.summary()

# Verify implementation
assert slam.initialized_count == 3
assert slam.correction_count == 3
assert len(slam.get_landmarks()) == 3

assert np.allclose(
    slam.get_robot_pose(),
    [185, 150, 0]
)

assert np.allclose(
    slam.sigma,
    slam.sigma.T
)

assert np.all(np.isfinite(slam.sigma))

print("\nLandmark initialization: PASSED")
print("Landmark correspondence: PASSED")
print("Robot motion prediction: PASSED")
print("Measurement correction: PASSED")
print("Covariance verification: PASSED")

print("\nComplete EKF-SLAM integration successful")
