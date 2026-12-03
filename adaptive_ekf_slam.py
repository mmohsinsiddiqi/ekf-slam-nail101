
import numpy as np

from ekf_slam_project import EKFSLAM
from adaptive_noise import AdaptiveNoise
from landmark_model import initialize_landmark
from ekf_correction import correct_measurement


class AdaptiveEKFSLAM(EKFSLAM):

    def __init__(
        self,
        initial_pose,
        n_landmarks,
        motion,
        Q
    ):

        super().__init__(
            initial_pose,
            n_landmarks,
            motion,
            Q
        )

        # Adaptive measurement noise model
        self.adaptive_noise = AdaptiveNoise(Q)

        # Simulation cycle counter
        self.cycle = 0

        # Store adaptive measurement statistics
        self.measurement_history = []
        self.cycle_history = []

    def update(self, measurements):

        self.cycle += 1

        accepted = 0
        adapted = 0
        rejected = 0
        initialized = 0

        for measurement in measurements:

            r, phi, signature = measurement

            # Ignore unidentified measurements
            if signature is None:
                continue

            if not np.all(
                np.isfinite([r, phi, signature])
            ):
                continue

            if r <= 0:
                continue

            signature = float(signature)

            z = np.array([
                r, phi, signature
            ], dtype=float)

            # Initialize new landmark
            if signature not in self.landmark_slots:

                j = len(self.landmark_slots)

                if j >= self.n_landmarks:
                    continue

                self.mean, self.sigma = (
                    initialize_landmark(
                        self.mean,
                        self.sigma,
                        z,
                        j,
                        self.Q
                    )
                )

                self.landmark_slots[signature] = j

                self.initialized_count += 1
                initialized += 1

                continue

            # Existing landmark
            j = self.landmark_slots[signature]

            # Evaluate measurement reliability
            adaptive_Q, decision = (
                self.adaptive_noise.evaluate(
                    self.mean,
                    self.sigma,
                    z,
                    j
                )
            )

            status = decision["status"]

            record = {
                "cycle": self.cycle,
                "signature": signature,
                "range": r,
                "bearing": phi,
                "nis": decision["nis"],
                "probability": decision["probability"],
                "scale": decision["scale"],
                "status": status
            }

            self.measurement_history.append(record)

            # Reject excessive measurement noise
            if status == "rejected":

                rejected += 1

                continue

            elif status == "adapted":

                adapted += 1

            else:

                accepted += 1

            # EKF correction with adaptive covariance
            (
                self.mean,
                self.sigma,
                innovation,
                K
            ) = correct_measurement(
                self.mean,
                self.sigma,
                z,
                j,
                adaptive_Q
            )

            self.innovation_history.append(
                innovation.copy()
            )

            self.correction_count += 1

        # Save updated robot position
        self.trajectory.append(
            self.mean[:3].copy()
        )

        # Save updated uncertainty
        uncertainty = np.trace(
            self.sigma[:2, :2]
        )

        self.uncertainty_history.append(
            uncertainty
        )

        # Save cycle statistics
        self.cycle_history.append({
            "cycle": self.cycle,
            "accepted": accepted,
            "adapted": adapted,
            "rejected": rejected,
            "initialized": initialized,
            "total_landmarks": self.initialized_count,
            "uncertainty": uncertainty
        })

    def adaptive_summary(self):

        self.summary()

        self.adaptive_noise.summary()

        print(
            "Total simulation cycles:",
            self.cycle
        )
