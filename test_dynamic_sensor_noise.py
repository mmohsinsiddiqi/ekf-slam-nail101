
import numpy as np

from dynamic_sensor_noise import DynamicSensorNoise


measurements = [
    [200.0, 0.5, 0.5]
    for _ in range(1000)
]

for level in [
    "normal",
    "low",
    "medium",
    "high"
]:

    sensor = DynamicSensorNoise(
        level=level,
        seed=42
    )

    noisy = np.asarray(
        sensor.apply(measurements)
    )

    range_rmse = np.sqrt(
        np.mean((noisy[:, 0] - 200.0) ** 2)
    )

    bearing_errors = (
        (noisy[:, 1] - 0.5 + np.pi)
        % (2 * np.pi)
        - np.pi
    )

    bearing_rmse = np.sqrt(
        np.mean(bearing_errors ** 2)
    )

    print("\nNoise level:", level)

    print(
        f"Range RMSE: {range_rmse:.4f}"
    )

    print(
        f"Bearing RMSE: {bearing_rmse:.4f}"
    )

    sensor.summary()

    assert np.all(np.isfinite(noisy))
    assert np.all(noisy[:, 0] > 0)
    assert np.all(noisy[:, 2] == 0.5)

    if level == "normal":

        assert np.allclose(
            noisy, measurements
        )

    else:

        assert range_rmse > 0
        assert bearing_rmse > 0

    print("Noise verification: PASSED")

print("\nAll dynamic sensor noise tests passed.")
