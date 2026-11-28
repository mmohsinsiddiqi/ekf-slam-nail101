
import numpy as np


def initialize_landmark(mean, sigma, measurement, j, Q):
    """
    Initialize a previously unobserved landmark.

    j: zero-based landmark index
    Q: measurement noise covariance matrix
    """

    mean = np.asarray(mean, dtype=float).copy()
    sigma = np.asarray(sigma, dtype=float).copy()
    Q = np.asarray(Q, dtype=float)

    x, y, theta = mean[:3]
    r, phi, signature = measurement

    angle = theta + phi

    # Landmark indices in the joint state
    idx = 3 + 3 * j
    slot = slice(idx, idx + 3)

    # Estimate landmark position
    mean[slot] = [
        x + r * np.cos(angle),
        y + r * np.sin(angle),
        signature
    ]

    # Jacobian with respect to robot pose
    C = np.array([
        [1, 0, -r * np.sin(angle)],
        [0, 1,  r * np.cos(angle)],
        [0, 0, 0]
    ])

    # Jacobian with respect to measurement
    D = np.array([
        [np.cos(angle), -r * np.sin(angle), 0],
        [np.sin(angle),  r * np.cos(angle), 0],
        [0, 0, 1]
    ])

    # Landmark covariance
    landmark_cov = (
        C @ sigma[:3, :3] @ C.T
        + D @ Q @ D.T
    )

    # Cross-covariance with the entire state
    cross_cov = C @ sigma[:3, :]

    sigma[slot, :] = cross_cov
    sigma[:, slot] = cross_cov.T

    # Set landmark covariance block
    sigma[slot, slot] = landmark_cov

    # Maintain covariance symmetry
    sigma = (sigma + sigma.T) / 2

    return mean, sigma
