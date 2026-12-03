
import numpy as np


class RobustLandmarkInitializer:

    def __init__(
        self,
        min_observations=3,
        consistency_radius=100.0,
        max_observations=10
    ):

        if not 2 <= min_observations <= max_observations:
            raise ValueError(
                "Invalid observation limits."
            )

        if consistency_radius <= 0:
            raise ValueError(
                "Consistency radius must be positive."
            )

        self.min_observations = min_observations

        self.consistency_radius = consistency_radius

        self.max_observations = max_observations

        self.candidates = {}

        self.history = []

        self.confirmed_count = 0

    # Convert observation to global coordinates
    def to_global(self, pose, measurement):

        x, y, theta = pose

        r, phi, signature = measurement

        angle = theta + phi

        return np.array([
            x + r * np.cos(angle),
            y + r * np.sin(angle)
        ])

    # Add a new tentative observation
    def observe(
        self,
        pose,
        measurement,
        cycle
    ):

        r, phi, signature = measurement

        signature = float(signature)

        position = self.to_global(
            pose, measurement
        )

        if signature not in self.candidates:

            self.candidates[signature] = []

        observations = self.candidates[
            signature
        ]

        # At most one observation per cycle
        if observations:

            if observations[-1]["cycle"] == cycle:

                return False

        observations.append({
            "cycle": cycle,
            "position": position.copy()
        })

        # Limit the size of the observation buffer
        if len(observations) > self.max_observations:

            observations.pop(0)

        points = np.asarray([
            item["position"]
            for item in observations
        ])

        # Pairwise distances between observations
        distances = np.linalg.norm(
            points[:, None, :]
            - points[None, :, :],
            axis=2
        )

        # Identify spatially consistent groups
        support = np.sum(
            distances <= self.consistency_radius,
            axis=1
        )

        # Select the largest consensus group
        best_index = int(
            np.argmax(support)
        )

        inliers = (
            distances[best_index]
            <= self.consistency_radius
        )

        consistent_count = int(
            np.sum(inliers)
        )

        # Current observation must also be consistent
        current_consistent = bool(
            inliers[-1]
        )

        confirmed = (
            consistent_count
            >= self.min_observations
            and current_consistent
        )

        # Store initialization statistics
        self.history.append({
            "cycle": cycle,
            "signature": signature,
            "observations": len(observations),
            "consistent_observations":
                consistent_count,
            "candidate_x": position[0],
            "candidate_y": position[1],
            "status": (
                "confirmed"
                if confirmed
                else "tentative"
            )
        })

        return confirmed

    # Remove candidate after initialization
    def confirm(self, signature):

        signature = float(signature)

        self.candidates.pop(
            signature, None
        )

        self.confirmed_count += 1

    def get_candidates(self):

        result = {}

        for signature, observations in (
            self.candidates.items()
        ):

            points = np.asarray([
                item["position"]
                for item in observations
            ])

            result[signature] = np.median(
                points, axis=0
            )

        return result

    def summary(self):

        print("\nROBUST LANDMARK SUMMARY")

        print(
            "Confirmed landmarks:",
            self.confirmed_count
        )

        print(
            "Remaining tentative landmarks:",
            len(self.candidates)
        )

        print(
            "Initialization observations:",
            len(self.history)
        )
