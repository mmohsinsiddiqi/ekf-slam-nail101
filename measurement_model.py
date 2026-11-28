
import numpy as np


def normalize_angle(angle):
    """Normalize an angle to [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def predict_measurement(mean, j):

    x, y, theta = mean[:3]

    idx = 3 + 3 * j

    mx, my, signature = mean[idx:idx + 3]

    dx = mx - x
    dy = my - y

    q = dx**2 + dy**2

    if q < 1e-12:
        raise ValueError(
            "Robot and landmark positions overlap."
        )

    distance = np.sqrt(q)

    bearing = normalize_angle(
        np.arctan2(dy, dx) - theta
    )

    z_pred = np.array([
        distance,
        bearing,
        signature
    ])

    H = np.zeros((3, len(mean)))

    # Robot pose Jacobian
    H[:, :3] = [
        [-dx / distance, -dy / distance, 0],
        [dy / q, -dx / q, -1],
        [0, 0, 0]
    ]

    # Landmark Jacobian
    H[:, idx:idx + 3] = [
        [dx / distance, dy / distance, 0],
        [-dy / q, dx / q, 0],
        [0, 0, 1]
    ]

    return z_pred, H
