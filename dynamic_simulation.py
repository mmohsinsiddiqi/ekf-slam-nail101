
import argparse
import numpy as np
import pandas as pd

from pathlib import Path
from time import perf_counter

from nail101.environment import demo_book_dots
from nail101.interface import Control_xy

from trajectory_generator import generate_trajectory
from adaptive_ekf_slam import AdaptiveEKFSLAM
from dynamic_sensor_noise import DynamicSensorNoise


class DynamicSimulation:

    # ==========================================
    # INITIALIZE SIMULATION
    # ==========================================

    def __init__(
        self,
        trajectory_type="rectangle",
        seed=42,
        range_variance=64.0,
        bearing_variance=0.001,
        noise_level="normal"
    ):

        np.random.seed(seed)

        self.trajectory_type = trajectory_type
        self.seed = seed

        # Initialize dynamic sensor noise
        self.sensor_noise = DynamicSensorNoise(
            level=noise_level,
            seed=seed + 10000
        )

        # Create NAIL101 environment
        self.env = demo_book_dots()

        self.initial_pose = self.get_true_pose()

        # Generate selected robot trajectory
        self.controls = generate_trajectory(
            trajectory_type=trajectory_type,
            initial_position=self.initial_pose[:2],
            seed=seed
        )

        # Measurement covariance matrix
        self.Q = np.diag([
            range_variance,
            bearing_variance,
            0.001
        ])

        # Initialize Adaptive EKF-SLAM
        self.slam = AdaptiveEKFSLAM(
            initial_pose=self.initial_pose,
            n_landmarks=len(self.env.map),
            motion=self.env.motion,
            Q=self.Q
        )

        # Initialize odometry
        self.odometry = self.initial_pose.copy()

        # Simulation cycle counter
        self.step = 0

        # Robot trajectory histories
        self.true_history = []
        self.odometry_history = []
        self.ekf_history = []

        # Simulation and map histories
        self.records = []
        self.map_history = []

        # Obtain initial sensor observations
        self.measurements = self.get_measurements()

        # Initialize landmark map
        self.slam.update(self.measurements)

        # Record initial state
        self.record_cycle(0.0)

    # ==========================================
    # GET ACTUAL ROBOT POSE
    # ==========================================

    def get_true_pose(self):

        return np.array([
            self.env.robot.x,
            self.env.robot.y,
            self.env.robot.theta
        ], dtype=float)

    # ==========================================
    # GET SENSOR MEASUREMENTS
    # ==========================================

    def get_measurements(self):

        # Obtain original NAIL101 measurements
        raw_measurements = list(
            self.env.sense_round()
        )

        # Preserve original sensor observations
        self.raw_measurements = raw_measurements

        # Apply selected dynamic noise condition
        history_start = len(
            self.sensor_noise.history
        )

        measurements = self.sensor_noise.apply(
            raw_measurements
        )

        # Associate injected noise with a cycle
        for record in (
            self.sensor_noise.history[history_start:]
        ):

            record["step"] = self.step

        return measurements

    # ==========================================
    # CHANGE SENSOR NOISE
    # ==========================================

    def set_noise_level(self, level):

        self.sensor_noise.set_level(level)

        print(
            f"Sensor noise changed to: {level}"
        )

        print(
            f"Outlier probability: "
            f"{self.sensor_noise.outlier_probability:.0%}"
        )

    # ==========================================
    # RECORD SIMULATION CYCLE
    # ==========================================

    def record_cycle(self, elapsed):

        true_pose = self.get_true_pose()

        estimated_pose = self.slam.get_robot_pose()

        # Save actual trajectory
        self.true_history.append(
            true_pose.copy()
        )

        # Save odometry trajectory
        self.odometry_history.append(
            self.odometry.copy()
        )

        # Save estimated EKF-SLAM trajectory
        self.ekf_history.append(
            estimated_pose.copy()
        )

        # Calculate odometry localization error
        odometry_error = np.linalg.norm(
            true_pose[:2] - self.odometry[:2]
        )

        # Calculate EKF-SLAM localization error
        ekf_error = np.linalg.norm(
            true_pose[:2] - estimated_pose[:2]
        )

        # Retrieve adaptive measurement statistics
        stats = self.slam.cycle_history[-1]

        # Save simulation statistics
        self.records.append({

            "step": self.step,

            "true_x": true_pose[0],
            "true_y": true_pose[1],
            "true_theta": true_pose[2],

            "odometry_x": self.odometry[0],
            "odometry_y": self.odometry[1],
            "odometry_theta": self.odometry[2],

            "ekf_x": estimated_pose[0],
            "ekf_y": estimated_pose[1],
            "ekf_theta": estimated_pose[2],

            "odometry_error": odometry_error,
            "ekf_error": ekf_error,

            "landmarks": self.slam.initialized_count,

            "accepted": stats["accepted"],
            "adapted": stats["adapted"],
            "rejected": stats["rejected"],
            "initialized": stats["initialized"],

            "uncertainty": stats["uncertainty"],
            "time_ms": elapsed,

            # Dynamic sensor noise parameters
            "noise_level": self.sensor_noise.level,

            "range_noise_std":
                self.sensor_noise.range_std,

            "bearing_noise_std":
                self.sensor_noise.bearing_std,

            "outlier_probability":
                self.sensor_noise.outlier_probability

        })

        # ======================================
        # UPDATE LANDMARK MAP EVERY CYCLE
        # ======================================

        for signature, position in (
            self.slam.get_landmarks().items()
        ):

            j = self.slam.landmark_slots[
                signature
            ]

            idx = 3 + 3 * j

            self.map_history.append({

                "step": self.step,

                "signature": signature,

                "x": position[0],
                "y": position[1],

                "cov_xx":
                    self.slam.sigma[idx, idx],

                "cov_xy":
                    self.slam.sigma[idx, idx + 1],

                "cov_yy":
                    self.slam.sigma[idx + 1, idx + 1],

                "noise_level":
                    self.sensor_noise.level

            })

    # ==========================================
    # EXECUTE NEXT SIMULATION CYCLE
    # ==========================================

    def next_cycle(self):

        # Check whether trajectory is completed
        if self.step >= len(self.controls):

            return False

        # Retrieve current movement command
        control = self.controls[self.step]

        # Move actual robot
        self.env.move(
            Control_xy(*control)
        )

        # Update odometry
        self.odometry = (
            self.env.motion.A @ self.odometry
            + self.env.motion.B @ control
        )

        # Advance cycle counter
        self.step += 1

        # Obtain observations and apply dynamic noise
        self.measurements = self.get_measurements()

        # Start EKF processing timer
        start = perf_counter()

        # EKF prediction
        self.slam.predict(control)

        # Adaptive measurement correction
        self.slam.update(
            self.measurements
        )

        # Calculate EKF processing time
        elapsed = (
            perf_counter() - start
        ) * 1000

        # Update robot state and landmark map
        self.record_cycle(elapsed)

        row = self.records[-1]

        # Display simulation progress
        print(
            f"Cycle {self.step:02d} | "
            f"Noise: {row['noise_level']} | "
            f"Outlier P: "
            f"{row['outlier_probability']:.0%} | "
            f"Landmarks: {row['landmarks']} | "
            f"Accepted: {row['accepted']} | "
            f"Adapted: {row['adapted']} | "
            f"Rejected: {row['rejected']} | "
            f"EKF error: {row['ekf_error']:.3f}"
        )

        return True

    # ==========================================
    # CALCULATE LANDMARK MAPPING ERROR
    # ==========================================

    def calculate_mapping_rmse(self):

        true_landmarks = {}

        for feature in self.env.map:

            center = feature.shape.centroid

            true_landmarks[
                float(feature.signature)
            ] = np.array([
                center.x,
                center.y
            ])

        estimated_landmarks = (
            self.slam.get_landmarks()
        )

        errors = []

        for signature, position in (
            estimated_landmarks.items()
        ):

            if signature in true_landmarks:

                error = np.linalg.norm(
                    position
                    - true_landmarks[signature]
                )

                errors.append(error)

        if not errors:

            return np.nan

        return float(
            np.sqrt(
                np.mean(np.square(errors))
            )
        )

    # ==========================================
    # SAVE SIMULATION RESULTS
    # ==========================================

    def save_results(self):

        output = (
            Path("results/dynamic")
            / f"{self.trajectory_type}_seed_{self.seed}"
        )

        output.mkdir(
            parents=True,
            exist_ok=True
        )

        # Create simulation DataFrame
        df = pd.DataFrame(
            self.records
        )

        # Save robot trajectory and cycle results
        df.to_csv(
            output / "simulation_results.csv",
            index=False
        )

        # Save dynamic landmark map history
        pd.DataFrame(
            self.map_history
        ).to_csv(
            output / "map_history.csv",
            index=False
        )

        # Save adaptive measurement decisions
        pd.DataFrame(
            self.slam.measurement_history
        ).to_csv(
            output / "measurement_history.csv",
            index=False
        )

        # Save injected sensor noise history
        pd.DataFrame(
            self.sensor_noise.history
        ).to_csv(
            output / "sensor_noise_history.csv",
            index=False
        )

        # Save final covariance matrix
        np.save(
            output / "covariance_matrix.npy",
            self.slam.sigma
        )

        # Save final state vector
        np.save(
            output / "final_state.npy",
            self.slam.mean
        )

        # Save base measurement covariance
        np.save(
            output / "measurement_covariance.npy",
            self.Q
        )

        # ======================================
        # CALCULATE PERFORMANCE METRICS
        # ======================================

        odometry_rmse = np.sqrt(
            np.mean(
                df["odometry_error"] ** 2
            )
        )

        ekf_rmse = np.sqrt(
            np.mean(
                df["ekf_error"] ** 2
            )
        )

        mapping_rmse = (
            self.calculate_mapping_rmse()
        )

        final_error = float(
            df["ekf_error"].iloc[-1]
        )

        mean_time = (
            df["time_ms"].iloc[1:].mean()
            if self.step > 0 else 0.0
        )

        adaptive = self.slam.adaptive_noise

        total_measurements = (
            adaptive.accepted_count
            + adaptive.adapted_count
            + adaptive.rejected_count
        )

        rejection_rate = (
            100 * adaptive.rejected_count
            / total_measurements
            if total_measurements > 0
            else 0.0
        )

        injected_outliers = sum(
            record["outlier"]
            for record in self.sensor_noise.history
        )

        # Calculate RMSE improvement
        improvement = (
            100 * (odometry_rmse - ekf_rmse)
            / odometry_rmse
            if odometry_rmse > 0
            else np.nan
        )

        # Save final performance summary
        summary = {

            "trajectory": self.trajectory_type,

            "seed": self.seed,

            "completed_movements": self.step,

            "last_noise_level":
                df["noise_level"].iloc[-1],

            "selected_noise_level":
                self.sensor_noise.level,

            "range_variance": self.Q[0, 0],

            "bearing_variance": self.Q[1, 1],

            "odometry_rmse": odometry_rmse,

            "ekf_rmse": ekf_rmse,

            "mapping_rmse": mapping_rmse,

            "final_error": final_error,

            "rmse_improvement_percent":
                improvement,

            "landmarks":
                self.slam.initialized_count,

            "accepted":
                adaptive.accepted_count,

            "adapted":
                adaptive.adapted_count,

            "rejected":
                adaptive.rejected_count,

            "rejection_rate": rejection_rate,

            "injected_outliers": injected_outliers,

            "mean_processing_time_ms": mean_time

        }

        pd.DataFrame(
            [summary]
        ).to_csv(
            output / "simulation_summary.csv",
            index=False
        )

        # ======================================
        # DISPLAY FINAL RESULTS
        # ======================================

        print("\n" + "=" * 55)

        print("DYNAMIC SIMULATION RESULTS")

        print("=" * 55)

        print(
            "Trajectory:",
            self.trajectory_type
        )

        print(
            "Seed:",
            self.seed
        )

        print(
            "Completed movements:",
            self.step
        )

        print(
            "Final applied noise:",
            df["noise_level"].iloc[-1]
        )

        print(
            f"Odometry RMSE: "
            f"{odometry_rmse:.4f}"
        )

        print(
            f"Adaptive EKF-SLAM RMSE: "
            f"{ekf_rmse:.4f}"
        )

        print(
            f"Landmark mapping RMSE: "
            f"{mapping_rmse:.4f}"
        )

        print(
            f"Final localization error: "
            f"{final_error:.4f}"
        )

        print(
            f"RMSE improvement: "
            f"{improvement:.2f}%"
        )

        print(
            f"Measurement rejection rate: "
            f"{rejection_rate:.2f}%"
        )

        print(
            "Injected outliers:",
            injected_outliers
        )

        print(
            f"Mean EKF processing time: "
            f"{mean_time:.4f} ms"
        )

        # Sensor noise statistics
        self.sensor_noise.summary()

        # Adaptive EKF-SLAM statistics
        self.slam.adaptive_summary()

        print("\nResults saved to:", output)

        return summary


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Dynamic Adaptive EKF-SLAM"
    )

    # Select robot trajectory
    parser.add_argument(
        "--trajectory",
        choices=[
            "rectangle",
            "circle",
            "zigzag",
            "random"
        ],
        default="rectangle"
    )

    # Select random seed
    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    # Select sensor noise level
    parser.add_argument(
        "--noise",
        choices=[
            "normal",
            "low",
            "medium",
            "high"
        ],
        default="normal"
    )

    # Enable changing sensor noise
    parser.add_argument(
        "--dynamic-noise",
        action="store_true"
    )

    # Use original measurement covariance
    parser.add_argument(
        "--baseline",
        action="store_true"
    )

    args = parser.parse_args()

    # ======================================
    # LOAD MEASUREMENT COVARIANCE
    # ======================================

    calibration_path = Path(
        "results/dynamic/calibration/best_Q.npy"
    )

    if args.baseline:

        Q = np.diag([
            64.0,
            0.001,
            0.001
        ])

        print(
            "Using baseline covariance."
        )

    elif calibration_path.exists():

        Q = np.load(
            calibration_path
        )

        print(
            "Using calibrated covariance."
        )

    else:

        raise FileNotFoundError(
            "Calibrated covariance not found. "
            "Run calibrate_adaptive_noise.py "
            "or use --baseline."
        )

    print("\nMeasurement covariance:")
    print(Q)

    # Initialize simulation
    simulation = DynamicSimulation(
        trajectory_type=args.trajectory,
        seed=args.seed,
        range_variance=float(Q[0, 0]),
        bearing_variance=float(Q[1, 1]),
        noise_level=(
            "normal"
            if args.dynamic_noise
            else args.noise
        )
    )

    # ======================================
    # DYNAMIC SENSOR NOISE SCHEDULE
    # ======================================

    noise_levels = [
        "normal",
        "low",
        "medium",
        "high"
    ]

    total_steps = len(
        simulation.controls
    )

    # ======================================
    # RUN SIMULATION
    # ======================================

    while simulation.step < total_steps:

        if args.dynamic_noise:

            progress = (
                simulation.step / total_steps
            )

            level_index = min(
                int(progress * 4),
                3
            )

            selected_noise = (
                noise_levels[level_index]
            )

            if (
                selected_noise
                != simulation.sensor_noise.level
            ):

                simulation.set_noise_level(
                    selected_noise
                )

        # Execute prediction and correction
        simulation.next_cycle()

    # Save all simulation results
    simulation.save_results()
