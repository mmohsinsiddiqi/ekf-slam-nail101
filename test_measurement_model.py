
import numpy as np

from measurement_model import (
    predict_measurement,
    normalize_angle
)

# Initialize state vector
mean = np.zeros(21)

# Robot position
mean[:3] = [150, 150, 0]

# Landmark positions
mean[3:6] = [250, 150, 0.5]
mean[6:9] = [150, 250, 1.5]
mean[9:12] = [50, 150, 2.5]

expected = [
    [100, 0, 0.5],
    [100, np.pi / 2, 1.5],
    [100, -np.pi, 2.5]
]

for j in range(3):

    z_pred, H = predict_measurement(mean, j)

    print(f"\nLandmark {j + 1}")

    print("Predicted measurement:", z_pred)

    print("Distance:", z_pred[0])

    print(
        "Bearing (degrees):",
        np.degrees(z_pred[1])
    )

    print("Signature:", z_pred[2])

    print("Jacobian dimensions:", H.shape)

    print("Measurement Jacobian:")
    print(H)

    # Verify predicted measurements
    error = z_pred - expected[j]
    error[1] = normalize_angle(error[1])

    assert np.allclose(error, 0)

    # Verify Jacobian dimensions
    assert H.shape == (3, 21)

    # Verify analytical Jacobian numerically
    epsilon = 1e-5
    H_numeric = np.zeros_like(H)

    for k in range(len(mean)):

        plus = mean.copy()
        minus = mean.copy()

        plus[k] += epsilon
        minus[k] -= epsilon

        z_plus, _ = predict_measurement(plus, j)
        z_minus, _ = predict_measurement(minus, j)

        difference = z_plus - z_minus
        difference[1] = normalize_angle(
            difference[1]
        )

        H_numeric[:, k] = difference / (2 * epsilon)

    assert np.allclose(H, H_numeric, atol=1e-6)

    print("Jacobian verification: PASSED")

print("\nMeasurement model completed successfully")
