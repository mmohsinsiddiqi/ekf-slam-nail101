
import numpy as np

from landmark_model import initialize_landmark

# Six landmarks, three parameters each
n_landmarks = 6
state_size = 3 + 3 * n_landmarks

mean = np.zeros(state_size)
mean[:3] = [150, 150, 0]

# Initial covariance
sigma = np.zeros((state_size, state_size))
sigma[:3, :3] = np.diag([1, 1, 0])
sigma[3:, 3:] = np.eye(18) * 1e10

# Example measurement noise
Q = np.diag([1.0, 0.01, 0.001])

# Test measurements: distance, bearing, signature
measurements = [
    [100, 0, 0.5],
    [100, np.pi / 2, 1.5],
    [100, np.pi, 2.5]
]

for j, measurement in enumerate(measurements):

    mean, sigma = initialize_landmark(
        mean,
        sigma,
        measurement,
        j,
        Q
    )

    idx = 3 + 3 * j

    print(f"\nLandmark {j + 1}")
    print("Measurement:", measurement)
    print("Estimated state:", mean[idx:idx + 3])

    print("Landmark covariance:")
    print(sigma[idx:idx + 3, idx:idx + 3])

# Verify landmark positions
assert np.allclose(mean[3:5], [250, 150])
assert np.allclose(mean[6:8], [150, 250])
assert np.allclose(mean[9:11], [50, 150])

# Verify covariance properties
assert np.allclose(sigma, sigma.T)
assert np.all(np.isfinite(sigma))

# Verify correlations between landmarks
assert np.allclose(sigma[3:5, 6:8], np.eye(2))

print("\nState vector dimension:", mean.shape)
print("Covariance dimension:", sigma.shape)

print("\nLandmark initialization completed successfully")
