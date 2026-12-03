import numpy as np
from scipy.stats import chi2

from measurement_model import (
    predict_measurement,
    normalize_angle
)


class AdaptiveNoise:

    def __init__(
        self,
        base_Q,
        confidence=0.95,
        rejection_confidence=0.999,
        max_scale=10.0
    ):

        self.base_Q = np.asarray(base_Q, dtype=float)

        self.threshold = chi2.ppf(confidence, df=2)

        self.rejection_threshold = chi2.ppf(
            rejection_confidence, df=2
        )

        self.max_scale = max_scale

        self.history = []

        self.accepted_count = 0
        self.adapted_count = 0
        self.rejected_count = 0

    def evaluate(
        self,
        mean,
        sigma,
        measurement,
        landmark_index
    ):

        measurement = np.asarray(
            measurement, dtype=float
        )

        # Predict sensor observation
        z_pred, H = predict_measurement(
            mean, landmark_index
        )

        # Calculate innovation
        innovation = measurement - z_pred

        innovation[1] = normalize_angle(
            innovation[1]
        )

        # Use range and bearing for gating
        e = innovation[:2]
        H_gate = H[:2, :]

        Q_gate = self.base_Q[:2, :2]

        S = (
            H_gate @ sigma @ H_gate.T
            + Q_gate
        )

        # Normalized Innovation Squared
        nis = float(
            e.T @ np.linalg.solve(S, e)
        )

        # Statistical consistency p-value
        probability = float(
            chi2.sf(nis, df=2)
        )

        adaptive_Q = self.base_Q.copy()

        scale = 1.0

        if nis <= self.threshold:

            status = "accepted"
            self.accepted_count += 1

        elif nis <= self.rejection_threshold:

            status = "adapted"

            scale = np.clip(
                nis / self.threshold,
                1.0,
                self.max_scale
            )

            adaptive_Q[:2, :2] *= scale

            self.adapted_count += 1

        else:

            status = "rejected"
            self.rejected_count += 1

        record = {
            "nis": nis,
            "probability": probability,
            "scale": float(scale),
            "status": status
        }

        self.history.append(record)

        return adaptive_Q, record

    def summary(self):

        print("\nADAPTIVE NOISE SUMMARY")

        print(
            "Accepted measurements:",
            self.accepted_count
        )

        print(
            "Adapted measurements:",
            self.adapted_count
        )

        print(
            "Rejected measurements:",
            self.rejected_count
        )

        print(
            "Total measurements:",
            len(self.history)
        )