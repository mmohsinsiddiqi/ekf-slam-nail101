
import numpy as np

from adaptive_noise import AdaptiveNoise

# Joint EKF-SLAM state
mean = np.zeros(21)

# Robot position
mean[:3] = [150, 150, 0]

# Known landmark
mean[3:6] = [250, 150, 0.5]

# Joint covariance
sigma = np.zeros((21, 21))

sigma[:3, :3] = np.diag([
    1.0, 1.0, 0.0
])

sigma[3:6, 3:6] = np.diag([
    1.0, 1.0, 0.001
])

sigma[6:, 6:] = np.eye(15) * 1e10

# Base measurement covariance
Q = np.diag([
    4.0,
    0.001,
    0.001
])

adaptive = AdaptiveNoise(Q)

# Different measurement noise conditions
measurements = [
    ("Normal", [101, 0, 0.5]),
    ("Moderately noisy", [107, 0, 0.5]),
    ("Extremely noisy", [150, 0, 0.5])
]

expected_status = [
    "accepted",
    "adapted",
    "rejected"
]

for i, (name, measurement) in enumerate(
    measurements
):

    adaptive_Q, result = adaptive.evaluate(
        mean,
        sigma,
        measurement,
        landmark_index=0
    )

    print("\nMeasurement:", name)

    print(
        "Observed range:",
        measurement[0]
    )

    print(
        "NIS:",
        round(result["nis"], 4)
    )

    print(
        "Consistency probability:",
        round(result["probability"], 6)
    )

    print(
        "Covariance scale:",
        round(result["scale"], 4)
    )

    print("Status:", result["status"])

    print("Measurement covariance:")
    print(adaptive_Q)

    assert (
        result["status"]
        == expected_status[i]
    )

    print("Verification: PASSED")

adaptive.summary()

assert adaptive.accepted_count == 1
assert adaptive.adapted_count == 1
assert adaptive.rejected_count == 1

print(
    "\nAdaptive noise tests completed successfully."
)
