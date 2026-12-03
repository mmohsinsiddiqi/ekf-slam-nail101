
import numpy as np


class DynamicSensorNoise:

    LEVELS = {
        "normal": (0.0, 0.0, 0.00),
        "low": (15.0, 0.02, 0.05),
        "medium": (40.0, 0.08, 0.15),
        "high": (100.0, 0.20, 0.30)
    }

    def __init__(self, level="normal", seed=42):

        self.rng = np.random.default_rng(seed)

        self.history = []

        self.set_level(level)

    def set_level(self, level):

        if level not in self.LEVELS:
            raise ValueError(
                f"Unknown noise level: {level}"
            )

        self.level = level

        (
            self.range_std,
            self.bearing_std,
            self.outlier_probability
        ) = self.LEVELS[level]

    def apply(self, measurements):

        noisy_measurements = []

        for measurement in measurements:

            r, phi, signature = measurement

            if signature is None:

                noisy_measurements.append(
                    measurement
                )

                continue

            if not np.all(
                np.isfinite([r, phi, signature])
            ) or r <= 0:

                noisy_measurements.append(
                    measurement
                )

                continue

            # Additional Gaussian noise
            range_error = self.rng.normal(
                0, self.range_std
            )

            bearing_error = self.rng.normal(
                0, self.bearing_std
            )

            # Randomly introduce extreme outliers
            is_outlier = (
                self.rng.random()
                < self.outlier_probability
            )

            if is_outlier:

                range_error += (
                    self.rng.choice([-1, 1])
                    * self.rng.uniform(200, 400)
                )

                bearing_error += (
                    self.rng.choice([-1, 1])
                    * self.rng.uniform(0.3, 0.8)
                )

            noisy_range = max(
                0.001, r + range_error
            )

            noisy_bearing = (
                (phi + bearing_error + np.pi)
                % (2 * np.pi)
                - np.pi
            )

            noisy_measurements.append([
                noisy_range,
                noisy_bearing,
                signature
            ])

            self.history.append({
                "noise_level": self.level,
                "signature": signature,
                "original_range": r,
                "noisy_range": noisy_range,
                "original_bearing": phi,
                "noisy_bearing": noisy_bearing,
                "outlier": bool(is_outlier),
                "outlier_probability":
                    self.outlier_probability
            })

        return noisy_measurements

    def summary(self):

        total = len(self.history)

        outliers = sum(
            record["outlier"]
            for record in self.history
        )

        print("\nDYNAMIC SENSOR NOISE SUMMARY")

        print("Current noise level:", self.level)
        print("Measurements:", total)
        print("Injected outliers:", outliers)

        if total > 0:

            print(
                f"Outlier rate: "
                f"{100 * outliers / total:.2f}%"
            )
