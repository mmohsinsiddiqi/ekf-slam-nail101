
import numpy as np

from motion_model import predict_motion
from landmark_model import initialize_landmark
from ekf_correction import correct_measurement


class EKFSLAM:

    def __init__(
        self,
        initial_pose,
        n_landmarks,
        motion,
        Q
    ):

        self.n_landmarks = n_landmarks
        self.motion = motion
        self.Q = np.asarray(Q, dtype=float)

        self.state_size = 3 + 3 * n_landmarks

        # Joint state vector
        self.mean = np.zeros(self.state_size)
        self.mean[:3] = initial_pose

        # Joint covariance matrix
        self.sigma = np.zeros((
            self.state_size,
            self.state_size
        ))

        # Initial landmark uncertainty
        self.sigma[3:, 3:] = (
            np.eye(3 * n_landmarks) * 1e10
        )

        # Landmark correspondence
        self.landmark_slots = {}

        # Simulation history
        self.trajectory = [
            self.mean[:3].copy()
        ]

        self.uncertainty_history = [
            np.trace(self.sigma[:2, :2])
        ]

        self.innovation_history = []

        self.initialized_count = 0
        self.correction_count = 0

    def predict(self, control):

        self.mean, self.sigma = predict_motion(
            self.mean,
            self.sigma,
            control,
            self.motion
        )

    def update(self, measurements):

        for measurement in measurements:

            r, phi, signature = measurement

            # Ignore unidentified landmarks
            if signature is None:
                continue

            # Reject invalid measurements
            if not np.all(np.isfinite(
                [r, phi, signature]
            )):
                continue

            if r <= 0:
                continue

            signature = float(signature)

            z = np.array([
                r, phi, signature
            ], dtype=float)

            # Initialize a new landmark
            if signature not in self.landmark_slots:

                j = len(self.landmark_slots)

                if j >= self.n_landmarks:
                    raise ValueError(
                        "Maximum landmark count exceeded."
                    )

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

            # Update an existing landmark
            else:

                j = self.landmark_slots[signature]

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
                    self.Q
                )

                self.innovation_history.append(
                    innovation.copy()
                )

                self.correction_count += 1

        # Record corrected robot position
        self.trajectory.append(
            self.mean[:3].copy()
        )

        self.uncertainty_history.append(
            np.trace(self.sigma[:2, :2])
        )

    def get_robot_pose(self):

        return self.mean[:3].copy()

    def get_landmarks(self):

        landmarks = {}

        for signature, j in (
            self.landmark_slots.items()
        ):

            idx = 3 + 3 * j

            landmarks[signature] = (
                self.mean[idx:idx + 2].copy()
            )

        return landmarks

    def get_covariance(self):

        return self.sigma.copy()

    def summary(self):

        print("\nEKF-SLAM SUMMARY")

        print(
            "Estimated robot pose:",
            self.get_robot_pose()
        )

        print(
            "Initialized landmarks:",
            self.initialized_count
        )

        print(
            "Measurement corrections:",
            self.correction_count
        )

        print(
            "State vector dimension:",
            self.mean.shape
        )

        print(
            "Covariance dimension:",
            self.sigma.shape
        )

        print("\nEstimated landmarks:")

        for signature, position in (
            self.get_landmarks().items()
        ):

            print(
                f"Signature {signature}: "
                f"{position}"
            )
