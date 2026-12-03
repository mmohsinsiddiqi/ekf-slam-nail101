
import numpy as np

from adaptive_ekf_slam import AdaptiveEKFSLAM

from robust_landmark import (
    RobustLandmarkInitializer
)


class RobustAdaptiveEKFSLAM(AdaptiveEKFSLAM):

    def __init__(
        self,
        initial_pose,
        n_landmarks,
        motion,
        Q,
        min_observations=3,
        consistency_radius=100.0,
        max_observations=10
    ):

        super().__init__(
            initial_pose,
            n_landmarks,
            motion,
            Q
        )

        self.robust_initializer = (
            RobustLandmarkInitializer(
                min_observations=min_observations,
                consistency_radius=consistency_radius,
                max_observations=max_observations
            )
        )

        self.robust_cycle = 0

        self.tentative_history = []

    # ==========================================
    # ROBUST MEASUREMENT UPDATE
    # ==========================================

    def update(self, measurements):

        self.robust_cycle += 1

        filtered_measurements = []

        pending_confirmations = set()

        # Predicted robot pose
        pose = self.mean[:3].copy()

        for measurement in measurements:

            r, phi, signature = measurement

            if signature is None:

                continue

            if not np.all(
                np.isfinite([r, phi, signature])
            ) or r <= 0:

                continue

            signature = float(signature)

            z = np.array([
                r, phi, signature
            ], dtype=float)

            # Existing landmarks:
            # use the adaptive EKF update
            if signature in self.landmark_slots:

                filtered_measurements.append(z)

                continue

            # Avoid duplicate confirmation
            # within the same cycle
            if signature in pending_confirmations:

                continue

            # Check available landmark slots
            if (
                len(self.landmark_slots)
                + len(pending_confirmations)
                >= self.n_landmarks
            ):

                continue

            # New landmark:
            # check observation consistency
            confirmed = (
                self.robust_initializer.observe(
                    pose=pose,
                    measurement=z,
                    cycle=self.robust_cycle
                )
            )

            if confirmed:

                filtered_measurements.append(z)

                pending_confirmations.add(
                    signature
                )

        # Execute existing adaptive correction
        # and initialize confirmed landmarks
        super().update(
            filtered_measurements
        )

        # Remove successfully initialized candidates
        for signature in pending_confirmations:

            if signature in self.landmark_slots:

                self.robust_initializer.confirm(
                    signature
                )

        # Save tentative landmark map
        candidates = (
            self.robust_initializer.get_candidates()
        )

        for signature, position in candidates.items():

            self.tentative_history.append({
                "cycle": self.robust_cycle,
                "signature": signature,
                "x": position[0],
                "y": position[1]
            })

    # ==========================================
    # GET TENTATIVE LANDMARKS
    # ==========================================

    def get_tentative_landmarks(self):

        return (
            self.robust_initializer.get_candidates()
        )

    # ==========================================
    # DISPLAY SUMMARY
    # ==========================================

    def adaptive_summary(self):

        super().adaptive_summary()

        self.robust_initializer.summary()
