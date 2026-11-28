
import numpy as np

from ekf_correction import correct_measurement
from measurement_model import predict_measurement

# Initialize joint state
mean = np.zeros(21)

# Estimated robot position
mean[:3] = [155, 150, 0]

# Estimated landmark position
mean[3:6] = [250, 150, 0.5]

# Initialize covariance
sigma = np.zeros((21, 21))

sigma[:3, :3] = np.diag([
    5.0, 5.0, 0.01
])

sigma[3:6, 3:6] = np.diag([
    2.0, 2.0, 0.001
])

sigma[6:, 6:] = np.eye(15) * 1e10

# Measurement noise covariance
Q = np.diag([
    1.0, 0.001, 0.001
])

# Actual sensor observation
measurement = np.array([
    100, 0, 0.5
])

# Before correction
z_before, _ = predict_measurement(mean, 0)

error_before = abs(
    measurement[0] - z_before[0]
)

variance_before = np.trace(
    sigma[:3, :3]
)

print("BEFORE CORRECTION")

print("Robot pose:", mean[:3])
print("Landmark:", mean[3:6])
print("Predicted measurement:", z_before)
print("Range error:", error_before)
print("Robot covariance trace:", variance_before)

# Apply EKF correction
mean, sigma, innovation, K = correct_measurement(
    mean,
    sigma,
    measurement,
    0,
    Q
)

# After correction
z_after, _ = predict_measurement(mean, 0)

error_after = abs(
    measurement[0] - z_after[0]
)

variance_after = np.trace(
    sigma[:3, :3]
)

print("\nAFTER CORRECTION")

print("Robot pose:", mean[:3])
print("Landmark:", mean[3:6])
print("Predicted measurement:", z_after)
print("Range error:", error_after)
print("Robot covariance trace:", variance_after)

print("\nInnovation:", innovation)
print("Kalman gain dimensions:", K.shape)

print("\nUpdated robot covariance:")
print(sigma[:3, :3])

# Verify correction
assert error_after < error_before
assert variance_after < variance_before

# Verify covariance properties
assert np.allclose(sigma, sigma.T)
assert np.all(np.isfinite(sigma))

# Verify positive semidefinite covariance
assert np.min(np.linalg.eigvalsh(sigma)) >= -1e-8

print("\nRange error reduction: PASSED")
print("Uncertainty reduction: PASSED")
print("Covariance symmetry: PASSED")
print("Covariance stability: PASSED")

print("\nEKF correction completed successfully")
