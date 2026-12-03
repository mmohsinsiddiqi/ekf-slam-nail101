
import numpy as np

from nail101.environment import demo_book_dots

from robust_ekf_slam import (
    RobustAdaptiveEKFSLAM
)


env = demo_book_dots()

Q = np.diag([
    4096.0,
    0.01,
    0.001
])

slam = RobustAdaptiveEKFSLAM(
    initial_pose=[150, 150, 0],
    n_landmarks=6,
    motion=env.motion,
    Q=Q,
    min_observations=3,
    consistency_radius=100.0
)


# True landmark position:
# (250, 150)

measurements = [

    # Excessively noisy first observation
    [350, 0.0, 0.5],

    # Three consistent observations
    [102, 0.01, 0.5],

    [98, -0.01, 0.5],

    [101, 0.005, 0.5]

]


for i, measurement in enumerate(
    measurements, start=1
):

    slam.update([
        measurement
    ])

    print(f"\nCycle {i}")

    print(
        "Measurement:",
        measurement
    )

    print(
        "Confirmed landmarks:",
        slam.get_landmarks()
    )

    print(
        "Tentative landmarks:",
        slam.get_tentative_landmarks()
    )

    # Landmark must not be initialized early
    if i < 4:

        assert slam.initialized_count == 0

    else:

        assert slam.initialized_count == 1


# Check final landmark position
estimated = slam.get_landmarks()[0.5]

actual = np.array([
    250.0,
    150.0
])

error = np.linalg.norm(
    estimated - actual
)

print("\nEstimated landmark:", estimated)

print(
    f"Landmark position error: {error:.4f}"
)

assert error < 5.0

assert np.all(
    np.isfinite(slam.sigma)
)

assert np.allclose(
    slam.sigma,
    slam.sigma.T
)

assert len(
    slam.get_tentative_landmarks()
) == 0

# Check correction of confirmed landmark
previous_corrections = slam.correction_count

slam.update([
    [100, 0.0, 0.5]
])

assert (
    slam.correction_count
    == previous_corrections + 1
)

slam.adaptive_summary()

print("\nFirst noisy observation ignored: PASSED")

print("Premature initialization prevented: PASSED")

print("Consistent observations confirmed: PASSED")

print("Landmark position accuracy: PASSED")

print("Existing landmark correction: PASSED")

print("Covariance verification: PASSED")

print(
    "\nRobust landmark initialization "
    "tests completed successfully."
)
