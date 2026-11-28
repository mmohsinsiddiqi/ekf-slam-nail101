
import numpy as np

from measurement_model import (
    predict_measurement,
    normalize_angle
)


def correct_measurement(mean, sigma, measurement, j, Q):
    """
    Correct the joint EKF-SLAM state using
    an observation of a previously initialized landmark.
    """

    mean = np.asarray(mean, dtype=float).copy()
    sigma = np.asarray(sigma, dtype=float).copy()
    measurement = np.asarray(measurement, dtype=float)
    Q = np.asarray(Q, dtype=float)

    # Predict measurement and calculate Jacobian
    z_pred, H = predict_measurement(mean, j)

    # Calculate innovation
    innovation = measurement - z_pred
    innovation[1] = normalize_angle(innovation[1])

    # Innovation covariance
    S = H @ sigma @ H.T + Q

    # Kalman gain using a linear solver
    PHt = sigma @ H.T

    K = np.linalg.solve(S, PHt.T).T

    # Correct the joint state
    mean = mean + K @ innovation

    # Normalize robot orientation
    mean[2] = normalize_angle(mean[2])

    # Joseph covariance update
    I = np.eye(len(mean))
    A = I - K @ H

    sigma = (
        A @ sigma @ A.T
        + K @ Q @ K.T
    )

    # Ensure covariance symmetry
    sigma = (sigma + sigma.T) / 2

    return mean, sigma, innovation, K
