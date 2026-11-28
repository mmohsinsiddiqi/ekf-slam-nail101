
import numpy as np

from nail101.environment import demo_book_dots
from motion_model import predict_motion

env = demo_book_dots()

n_landmarks = len(env.map)
state_size = 3 + 3 * n_landmarks

# Initialize state
mean = np.zeros(state_size)

mean[:3] = [150, 150, 0]

# Initialize covariance
sigma = np.zeros((state_size, state_size))
sigma[3:, 3:] = np.eye(3 * n_landmarks) * 1e10

print("Initial robot state:", mean[:3])
print("State vector dimension:", mean.shape)
print("Covariance dimension:", sigma.shape)

controls = [
    [35, 0],
    [35, 0],
    [0, 35],
    [0, 35],
    [-35, 0]
]

for i, control in enumerate(controls, start=1):

    mean, sigma = predict_motion(
        mean,
        sigma,
        control,
        env.motion
    )

    print(f"\nStep {i}")
    print("Control:", control)
    print("Predicted robot state:", mean[:3])
    print("Robot covariance:")
    print(sigma[:3, :3])

assert np.allclose(mean[:3], [185, 220, 0])
assert np.allclose(sigma[:3, :3], np.diag([5, 5, 0]))
assert np.allclose(sigma, sigma.T)

print("\nMotion prediction completed successfully")
