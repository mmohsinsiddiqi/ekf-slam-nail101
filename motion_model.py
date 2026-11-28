
import numpy as np


def predict_motion(mean, sigma, control, motion):
    """
    Predict the joint robot and landmark state
    using the NAIL101 Cartesian XY motion model.
    """

    mean = np.asarray(mean, dtype=float).copy()
    sigma = np.asarray(sigma, dtype=float).copy()
    control = np.asarray(control, dtype=float)

    n = len(mean)

    # Predict robot position
    mean[:3] = (
        motion.A @ mean[:3]
        + motion.B @ control
    )

    # Full state transition Jacobian
    G = np.eye(n)
    G[:3, :3] = motion.A

    # Full motion noise covariance
    R = np.zeros((n, n))
    R[:3, :3] = motion.R

    # Predict joint covariance
    sigma = G @ sigma @ G.T + R

    # Ensure covariance symmetry
    sigma = (sigma + sigma.T) / 2

    return mean, sigma
