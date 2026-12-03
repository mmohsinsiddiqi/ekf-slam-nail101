
import numpy as np

from nail101.environment import demo_book_dots
from adaptive_ekf_slam import AdaptiveEKFSLAM

env = demo_book_dots()

Q = np.diag([
    4.0,
    0.001,
    0.001
])

slam = AdaptiveEKFSLAM(
    initial_pose=[150, 150, 0],
    n_landmarks=6,
    motion=env.motion,
    Q=Q
)

print("Adaptive EKF-SLAM initialized")

# Cycle 1: Initialize landmark
slam.update([
    [100, 0, 0.5]
])

print("\nCycle 1: Landmark initialization")
print("Landmarks:", slam.get_landmarks())

assert slam.initialized_count == 1

# Predict robot movement
slam.predict([35, 0])

# Cycle 2: Reliable measurement
slam.update([
    [65, 0, 0.5]
])

print("\nCycle 2: Reliable measurement")
print(slam.measurement_history[-1])

assert (
    slam.measurement_history[-1]["status"]
    == "accepted"
)

# Cycle 3: Excessively noisy measurement
state_before = slam.mean.copy()
cov_before = slam.sigma.copy()

slam.update([
    [300, 0, 0.5]
])

print("\nCycle 3: Noisy measurement")
print(slam.measurement_history[-1])

assert (
    slam.measurement_history[-1]["status"]
    == "rejected"
)

# Rejected measurements must not change state
assert np.allclose(
    slam.mean,
    state_before
)

assert np.allclose(
    slam.sigma,
    cov_before
)

# Verify covariance
assert np.all(np.isfinite(slam.sigma))
assert np.allclose(slam.sigma, slam.sigma.T)

slam.adaptive_summary()

print("\nCycle history:")

for record in slam.cycle_history:
    print(record)

print("\nLandmark initialization: PASSED")
print("Measurement acceptance: PASSED")
print("Noisy measurement rejection: PASSED")
print("State preservation: PASSED")
print("Covariance verification: PASSED")

print(
    "\nAdaptive EKF-SLAM integration successful."
)
