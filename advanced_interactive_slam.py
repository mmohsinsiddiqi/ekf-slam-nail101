
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter

from matplotlib.widgets import (
    Button,
    RadioButtons,
    Slider
)

from matplotlib.patches import Ellipse

from nail101.environment import demo_book_dots
from nail101.interface import Control_xy

from trajectory_generator import generate_trajectory

from ekf_slam_project import EKFSLAM
from adaptive_ekf_slam import AdaptiveEKFSLAM
from robust_ekf_slam import RobustAdaptiveEKFSLAM


# ==========================================
# SIMULATION CONFIGURATION
# ==========================================

NOISE_LEVELS = {
    "Normal": (0, 0.0, 0.0),
    "Low": (15, 0.02, 0.05),
    "Medium": (40, 0.08, 0.15),
    "High": (100, 0.20, 0.30)
}

ALGORITHMS = [
    "Standard",
    "Adaptive",
    "Robust Adaptive"
]

TRAJECTORIES = [
    "Rectangle",
    "Circle",
    "Zigzag",
    "Random"
]


# ==========================================
# ADVANCED INTERACTIVE SIMULATOR
# ==========================================

class AdvancedInteractiveSLAM:

    def __init__(self):

        self.seed = 42

        self.algorithm = "Robust Adaptive"

        self.trajectory_type = "Rectangle"

        self.noise_level = "Normal"

        self.range_sd = 0.0

        self.bearing_sd = 0.0

        self.outlier_probability = 0.0

        self.min_observations = 3

        self.consistency_radius = 100.0

        self.speed = 1.0

        self.running = False

        self.Q = np.load(
            "results/dynamic/calibration/best_Q.npy"
        )

        self.fig, axes = plt.subplots(
            2, 2,
            figsize=(17, 10)
        )

        self.ax_environment = axes[0, 0]
        self.ax_map = axes[0, 1]
        self.ax_error = axes[1, 0]
        self.ax_measurements = axes[1, 1]

        self.fig.subplots_adjust(
            left=0.07,
            right=0.73,
            bottom=0.12,
            top=0.90,
            hspace=0.38,
            wspace=0.27
        )

        self.fig.canvas.manager.set_window_title(
            "Advanced EKF-SLAM Simulator"
        )

        self.timer = (
            self.fig.canvas.new_timer(
                interval=400
            )
        )

        self.timer.add_callback(
            self.tick
        )

        self.create_controls()

        self.initialize_simulation()

        self.draw()

        self.fig.canvas.mpl_connect(
            "close_event",
            self.close
        )

    # ======================================
    # CREATE INTERACTIVE CONTROLS
    # ======================================

    def create_controls(self):

        self.fig.text(
            0.76, 0.94,
            "SIMULATION CONTROLS",
            fontsize=12,
            fontweight="bold"
        )

        # Algorithm selection
        ax_algorithm = self.fig.add_axes(
            [0.76, 0.79, 0.22, 0.13]
        )

        ax_algorithm.set_title(
            "Algorithm", fontsize=10
        )

        self.algorithm_radio = RadioButtons(
            ax_algorithm,
            ALGORITHMS,
            active=2
        )

        self.algorithm_radio.on_clicked(
            self.change_algorithm
        )

        # Trajectory selection
        ax_trajectory = self.fig.add_axes(
            [0.76, 0.62, 0.22, 0.14]
        )

        ax_trajectory.set_title(
            "Trajectory", fontsize=10
        )

        self.trajectory_radio = RadioButtons(
            ax_trajectory,
            TRAJECTORIES,
            active=0
        )

        self.trajectory_radio.on_clicked(
            self.change_trajectory
        )

        # Sensor noise presets
        ax_noise = self.fig.add_axes(
            [0.76, 0.45, 0.22, 0.14]
        )

        ax_noise.set_title(
            "Sensor noise preset",
            fontsize=10
        )

        self.noise_radio = RadioButtons(
            ax_noise,
            list(NOISE_LEVELS),
            active=0
        )

        self.noise_radio.on_clicked(
            self.change_noise
        )

        # Slider helper
        def make_slider(
            label,
            y,
            minimum,
            maximum,
            initial,
            step
        ):

            ax = self.fig.add_axes(
                [0.82, y, 0.14, 0.023]
            )

            slider = Slider(
                ax,
                label,
                minimum,
                maximum,
                valinit=initial,
                valstep=step
            )

            return slider

        # Outlier probability
        self.prob_slider = make_slider(
            "Outlier %",
            0.395,
            0, 100, 0, 1
        )

        # Additional range noise
        self.range_slider = make_slider(
            "Range SD",
            0.350,
            0, 200, 0, 1
        )

        # Additional bearing noise
        self.bearing_slider = make_slider(
            "Bearing SD",
            0.305,
            0, 0.5, 0, 0.01
        )

        # Robust landmark settings
        self.obs_slider = make_slider(
            "Min. obs.",
            0.245,
            2, 10, 3, 1
        )

        self.radius_slider = make_slider(
            "Radius",
            0.200,
            20, 250, 100, 5
        )

        self.speed_slider = make_slider(
            "Speed",
            0.145,
            0.5, 5, 1, 0.5
        )

        self.prob_slider.on_changed(
            self.change_sensor_parameters
        )

        self.range_slider.on_changed(
            self.change_sensor_parameters
        )

        self.bearing_slider.on_changed(
            self.change_sensor_parameters
        )

        self.obs_slider.on_changed(
            self.change_robust_parameters
        )

        self.radius_slider.on_changed(
            self.change_robust_parameters
        )

        self.speed_slider.on_changed(
            self.change_speed
        )

        # Start / Pause / Step / Reset / Save
        button_names = [
            ("Start", self.start),
            ("Pause", self.pause),
            ("Step", self.step_once),
            ("Reset", self.reset),
            ("Save", self.save)
        ]

        self.buttons = []

        for i, (name, callback) in enumerate(
            button_names
        ):

            ax_button = self.fig.add_axes(
                [0.07 + i * 0.125,
                 0.035,
                 0.105,
                 0.045]
            )

            button = Button(
                ax_button,
                name
            )

            button.on_clicked(callback)

            self.buttons.append(button)

        self.status_text = self.fig.text(
            0.76, 0.025,
            "",
            fontsize=9
        )

    # ======================================
    # INITIALIZE SIMULATION
    # ======================================

    def initialize_simulation(self):

        np.random.seed(self.seed)

        self.rng = np.random.default_rng(
            self.seed + 10000
        )

        self.env = demo_book_dots()

        self.initial_pose = self.get_true_pose()

        self.odometry = self.initial_pose.copy()

        self.n_landmarks = len(self.env.map)

        self.controls = generate_trajectory(
            trajectory_type=(
                self.trajectory_type.lower()
            ),
            initial_position=(
                self.initial_pose[:2]
            ),
            seed=self.seed
        )

        parameters = dict(
            initial_pose=(
                self.initial_pose.copy()
            ),
            n_landmarks=self.n_landmarks,
            motion=self.env.motion,
            Q=self.Q.copy()
        )

        if self.algorithm == "Standard":

            self.slam = EKFSLAM(
                **parameters
            )

        elif self.algorithm == "Adaptive":

            self.slam = AdaptiveEKFSLAM(
                **parameters
            )

        else:

            self.slam = RobustAdaptiveEKFSLAM(
                **parameters,
                min_observations=(
                    self.min_observations
                ),
                consistency_radius=(
                    self.consistency_radius
                ),
                max_observations=10
            )

        self.actual_landmarks = {}

        for feature in self.env.map:

            center = feature.shape.centroid

            self.actual_landmarks[
                float(feature.signature)
            ] = np.array([
                center.x,
                center.y
            ])

        self.step = 0

        self.records = []

        self.map_history = []

        self.sensor_history = []

        self.last_measurements = []

        self.injected_outliers = 0

        # Initial observations
        start = perf_counter()

        self.last_measurements = (
            self.generate_measurements()
        )

        self.slam.update(
            self.last_measurements
        )

        elapsed = (
            perf_counter() - start
        ) * 1000

        self.record(elapsed)

    # ======================================
    # GET ACTUAL ROBOT POSE
    # ======================================

    def get_true_pose(self):

        return np.array([
            self.env.robot.x,
            self.env.robot.y,
            self.env.robot.theta
        ], dtype=float)

    # ======================================
    # LIVE SENSOR NOISE
    # ======================================

    def generate_measurements(self):

        original = list(
            self.env.sense_round()
        )

        noisy = []

        for measurement in original:

            r, phi, signature = measurement

            if signature is None:

                continue

            if not np.all(
                np.isfinite([r, phi, signature])
            ) or r <= 0:

                continue

            # Additional Gaussian noise
            new_range = (
                r + self.rng.normal(
                    0, self.range_sd
                )
            )

            new_bearing = (
                phi + self.rng.normal(
                    0, self.bearing_sd
                )
            )

            # Randomly inject an outlier
            is_outlier = (
                self.rng.random()
                < self.outlier_probability
            )

            if is_outlier:

                new_range += (
                    self.rng.choice([-1, 1])
                    * self.rng.uniform(200, 400)
                )

                new_bearing += (
                    self.rng.choice([-1, 1])
                    * self.rng.uniform(0.3, 0.8)
                )

                self.injected_outliers += 1

            new_range = max(
                0.001, new_range
            )

            new_bearing = (
                (new_bearing + np.pi)
                % (2 * np.pi)
                - np.pi
            )

            noisy.append(
                np.array([
                    new_range,
                    new_bearing,
                    signature
                ], dtype=float)
            )

            self.sensor_history.append({
                "step": self.step,
                "signature": signature,
                "original_range": r,
                "noisy_range": new_range,
                "original_bearing": phi,
                "noisy_bearing": new_bearing,
                "outlier": bool(is_outlier),
                "outlier_probability":
                    self.outlier_probability
            })

        return noisy

    # ======================================
    # EXECUTE ONE SIMULATION CYCLE
    # ======================================

    def advance(self):

        if self.step >= len(self.controls):

            self.running = False

            self.timer.stop()

            return

        control = self.controls[
            self.step
        ]

        self.env.move(
            Control_xy(*control)
        )

        self.odometry = (
            self.env.motion.A @ self.odometry
            + self.env.motion.B @ control
        )

        self.step += 1

        self.last_measurements = (
            self.generate_measurements()
        )

        start = perf_counter()

        self.slam.predict(control)

        self.slam.update(
            self.last_measurements
        )

        elapsed = (
            perf_counter() - start
        ) * 1000

        self.record(elapsed)

        self.draw()

        if self.step >= len(self.controls):

            self.running = False

            self.timer.stop()

            self.draw()

            print(
                "\nSimulation completed."
            )

    # ======================================
    # GET TENTATIVE LANDMARKS
    # ======================================

    def get_tentative(self):

        if hasattr(
            self.slam,
            "get_tentative_landmarks"
        ):

            return (
                self.slam.get_tentative_landmarks()
            )

        return {}

    # ======================================
    # GET MEASUREMENT STATISTICS
    # ======================================

    def get_statistics(self):

        if hasattr(
            self.slam,
            "adaptive_noise"
        ):

            noise = self.slam.adaptive_noise

            return (
                noise.accepted_count,
                noise.adapted_count,
                noise.rejected_count
            )

        return (
            self.slam.correction_count,
            0,
            0
        )

    # ======================================
    # RECORD RESULTS
    # ======================================

    def record(self, processing_time):

        actual = self.get_true_pose()

        estimated = self.slam.get_robot_pose()

        landmarks = self.slam.get_landmarks()

        tentative = self.get_tentative()

        accepted, adapted, rejected = (
            self.get_statistics()
        )

        self.records.append({

            "step": self.step,

            "algorithm": self.algorithm,

            "trajectory": self.trajectory_type,

            "noise_level": self.noise_level,

            "true_x": actual[0],

            "true_y": actual[1],

            "odom_x": self.odometry[0],

            "odom_y": self.odometry[1],

            "ekf_x": estimated[0],

            "ekf_y": estimated[1],

            "odometry_error":
                np.linalg.norm(
                    actual[:2]
                    - self.odometry[:2]
                ),

            "ekf_error":
                np.linalg.norm(
                    actual[:2]
                    - estimated[:2]
                ),

            "confirmed_landmarks":
                len(landmarks),

            "tentative_landmarks":
                len(tentative),

            "accepted": accepted,

            "adapted": adapted,

            "rejected": rejected,

            "injected_outliers":
                self.injected_outliers,

            "outlier_probability":
                self.outlier_probability,

            "range_sd": self.range_sd,

            "bearing_sd": self.bearing_sd,

            "min_observations":
                self.min_observations,

            "consistency_radius":
                self.consistency_radius,

            "processing_time_ms":
                processing_time
        })

        # Record confirmed landmark map
        for signature, position in (
            landmarks.items()
        ):

            self.map_history.append({

                "step": self.step,

                "signature": signature,

                "x": position[0],

                "y": position[1],

                "status": "confirmed"
            })

        # Record tentative landmark map
        for signature, position in (
            tentative.items()
        ):

            self.map_history.append({

                "step": self.step,

                "signature": signature,

                "x": position[0],

                "y": position[1],

                "status": "tentative"
            })

    # ======================================
    # DRAW COVARIANCE ELLIPSE
    # ======================================

    def draw_ellipse(
        self,
        ax,
        center,
        covariance,
        color="royalblue"
    ):

        covariance = (
            covariance + covariance.T
        ) / 2

        values, vectors = (
            np.linalg.eigh(covariance)
        )

        values = np.maximum(
            values, 0
        )

        order = np.argsort(
            values
        )[::-1]

        values = values[order]

        vectors = vectors[:, order]

        angle = np.degrees(
            np.arctan2(
                vectors[1, 0],
                vectors[0, 0]
            )
        )

        width, height = (
            2 * np.sqrt(
                5.991 * values
            )
        )

        ellipse = Ellipse(
            xy=center,
            width=width,
            height=height,
            angle=angle,
            facecolor=color,
            edgecolor=color,
            alpha=0.15
        )

        ax.add_patch(ellipse)

    # ======================================
    # DRAW ACTUAL ENVIRONMENT
    # ======================================

    def draw_environment(self, data):

        ax = self.ax_environment

        ax.clear()

        ax.plot(
            data["true_x"],
            data["true_y"],
            color="green",
            linewidth=2,
            label="Actual trajectory"
        )

        pose = self.get_true_pose()

        ax.scatter(
            pose[0],
            pose[1],
            marker="^",
            s=110,
            color="green",
            label="Actual robot",
            zorder=5
        )

        for signature, position in (
            self.actual_landmarks.items()
        ):

            ax.scatter(
                position[0],
                position[1],
                s=70,
                color="black"
            )

            ax.annotate(
                f"L{signature}",
                position,
                xytext=(5, 5),
                textcoords="offset points"
            )

        ax.set_title(
            "Actual Environment"
        )

        ax.set_xlim(-50, 655)

        ax.set_ylim(-50, 500)

        ax.set_aspect("equal")

        ax.grid(alpha=0.25)

        ax.legend(
            loc="upper right",
            fontsize=8
        )

    # ======================================
    # DRAW ESTIMATED MAP
    # ======================================

    def draw_map(self, data):

        ax = self.ax_map

        ax.clear()

        ax.plot(
            data["odom_x"],
            data["odom_y"],
            linestyle="--",
            color="gray",
            label="Odometry"
        )

        ax.plot(
            data["ekf_x"],
            data["ekf_y"],
            color="royalblue",
            linewidth=2,
            label="EKF trajectory"
        )

        pose = self.slam.get_robot_pose()

        ax.scatter(
            pose[0],
            pose[1],
            color="royalblue",
            marker="^",
            s=100,
            label="Estimated robot"
        )

        # Actual landmarks for reference
        for position in (
            self.actual_landmarks.values()
        ):

            ax.scatter(
                position[0],
                position[1],
                facecolors="none",
                edgecolors="gray",
                s=60
            )

        # Confirmed landmarks
        confirmed = self.slam.get_landmarks()

        for signature, position in (
            confirmed.items()
        ):

            ax.scatter(
                position[0],
                position[1],
                color="royalblue",
                marker="x",
                s=85
            )

            ax.annotate(
                f"L{signature}",
                position,
                xytext=(5, 5),
                textcoords="offset points",
                color="royalblue"
            )

            slot = self.slam.landmark_slots[
                signature
            ]

            index = 3 + 3 * slot

            covariance = self.slam.sigma[
                index:index + 2,
                index:index + 2
            ]

            self.draw_ellipse(
                ax,
                position,
                covariance
            )

        # Tentative landmarks
        tentative = self.get_tentative()

        for signature, position in (
            tentative.items()
        ):

            ax.scatter(
                position[0],
                position[1],
                facecolors="none",
                edgecolors="darkorange",
                marker="o",
                s=110,
                linewidths=2
            )

            count = len(
                self.slam.robust_initializer
                .candidates[signature]
            )

            ax.annotate(
                f"T{signature} ({count})",
                position,
                xytext=(5, 5),
                textcoords="offset points",
                color="darkorange",
                fontsize=8
            )

        self.draw_ellipse(
            ax,
            pose[:2],
            self.slam.sigma[:2, :2]
        )

        # Legend entries
        ax.scatter(
            [], [],
            marker="x",
            color="royalblue",
            label="Confirmed landmark"
        )

        ax.scatter(
            [], [],
            marker="o",
            facecolors="none",
            edgecolors="darkorange",
            label="Tentative landmark"
        )

        ax.set_title(
            f"{self.algorithm} — Estimated Map"
        )

        ax.set_xlim(-50, 655)

        ax.set_ylim(-50, 500)

        ax.set_aspect("equal")

        ax.grid(alpha=0.25)

        ax.legend(
            loc="upper right",
            fontsize=7
        )

    # ======================================
    # DRAW LOCALIZATION ERRORS
    # ======================================

    def draw_errors(self, data):

        ax = self.ax_error

        ax.clear()

        ax.plot(
            data["step"],
            data["odometry_error"],
            color="gray",
            linestyle="--",
            label="Odometry error"
        )

        ax.plot(
            data["step"],
            data["ekf_error"],
            color="royalblue",
            linewidth=2,
            label="EKF error"
        )

        ax.set_title(
            "Localization Error"
        )

        ax.set_xlabel(
            "Simulation movement"
        )

        ax.set_ylabel(
            "Position error"
        )

        ax.set_xlim(
            0, max(1, len(self.controls))
        )

        ax.grid(alpha=0.25)

        ax.legend(fontsize=8)

    # ======================================
    # DRAW MEASUREMENT STATISTICS
    # ======================================

    def draw_measurements(self):

        ax = self.ax_measurements

        ax.clear()

        accepted, adapted, rejected = (
            self.get_statistics()
        )

        values = [
            accepted,
            adapted,
            rejected
        ]

        bars = ax.bar(
            [
                "Accepted",
                "Adapted",
                "Rejected"
            ],
            values,
            color=[
                "seagreen",
                "darkorange",
                "firebrick"
            ]
        )

        ax.bar_label(
            bars, padding=3
        )

        ax.set_title(
            "Cumulative Measurement Decisions"
        )

        ax.set_ylabel(
            "Repeat observations"
        )

        ax.set_ylim(
            0, max(5, max(values) * 1.2)
        )

        ax.grid(
            axis="y", alpha=0.25
        )

    # ======================================
    # REFRESH COMPLETE DASHBOARD
    # ======================================

    def draw(self):

        data = pd.DataFrame(
            self.records
        )

        self.draw_environment(data)

        self.draw_map(data)

        self.draw_errors(data)

        self.draw_measurements()

        odometry_rmse = np.sqrt(
            np.mean(
                data["odometry_error"] ** 2
            )
        )

        ekf_rmse = np.sqrt(
            np.mean(
                data["ekf_error"] ** 2
            )
        )

        confirmed = len(
            self.slam.get_landmarks()
        )

        tentative = len(
            self.get_tentative()
        )

        state = (
            "Completed"
            if self.step >= len(self.controls)
            else (
                "Running"
                if self.running
                else "Paused"
            )
        )

        self.fig.suptitle(
            "ADVANCED EKF-SLAM SIMULATOR\n"
            f"{self.algorithm} | "
            f"{self.trajectory_type} | "
            f"{self.noise_level} Noise",
            fontsize=16,
            fontweight="bold"
        )

        self.status_text.set_text(
            f"Status: {state}\n"
            f"Movement: "
            f"{self.step}/{len(self.controls)}\n"
            f"Confirmed: {confirmed}/"
            f"{self.n_landmarks} | "
            f"Tentative: {tentative}\n"
            f"Odometry RMSE: {odometry_rmse:.3f}\n"
            f"EKF RMSE: {ekf_rmse:.3f}\n"
            f"Injected outliers: "
            f"{self.injected_outliers}"
        )

        self.fig.canvas.draw_idle()

    # ======================================
    # INTERACTIVE PARAMETER CALLBACKS
    # ======================================

    def change_algorithm(self, value):

        self.algorithm = value

        self.reset(None)

    def change_trajectory(self, value):

        self.trajectory_type = value

        self.reset(None)

    def change_noise(self, value):

        self.noise_level = value

        r, b, p = NOISE_LEVELS[value]

        for slider, setting in [

            (self.range_slider, r),

            (self.bearing_slider, b),

            (self.prob_slider, p * 100)

        ]:

            slider.eventson = False

            slider.set_val(setting)

            slider.eventson = True

        self.range_sd = r

        self.bearing_sd = b

        self.outlier_probability = p

        self.draw()

    def change_sensor_parameters(self, value):

        self.noise_level = "Custom"

        self.range_sd = float(
            self.range_slider.val
        )

        self.bearing_sd = float(
            self.bearing_slider.val
        )

        self.outlier_probability = (
            float(self.prob_slider.val)
            / 100
        )

        self.draw()

    def change_robust_parameters(self, value):

        self.min_observations = int(
            self.obs_slider.val
        )

        self.consistency_radius = float(
            self.radius_slider.val
        )

        if hasattr(
            self.slam,
            "robust_initializer"
        ):

            initializer = (
                self.slam.robust_initializer
            )

            initializer.min_observations = (
                self.min_observations
            )

            initializer.consistency_radius = (
                self.consistency_radius
            )

        self.draw()

    def change_speed(self, value):

        self.speed = float(value)

        self.timer.interval = int(
            400 / self.speed
        )

    # ======================================
    # SIMULATION BUTTONS
    # ======================================

    def start(self, event):

        if self.step >= len(self.controls):

            return

        self.running = True

        self.timer.start()

        self.draw()

    def pause(self, event):

        self.running = False

        self.timer.stop()

        self.draw()

    def step_once(self, event):

        self.pause(None)

        self.advance()

    def tick(self):

        if self.running:

            self.advance()

    def reset(self, event):

        self.running = False

        self.timer.stop()

        self.initialize_simulation()

        self.draw()

    def close(self, event):

        self.running = False

        self.timer.stop()

    # ======================================
    # SAVE RESULTS
    # ======================================

    def save(self, event):

        from datetime import datetime

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        name = (
            f"{self.algorithm.lower().replace(' ', '_')}"
            f"_{self.trajectory_type.lower()}"
            f"_seed_{self.seed}"
            f"_{timestamp}"
        )

        output = Path(
            "results/dynamic/advanced_simulator"
        ) / name

        output.mkdir(
            parents=True,
            exist_ok=True
        )

        figures = Path(
            "figures/dynamic/advanced_simulator"
        )

        figures.mkdir(
            parents=True,
            exist_ok=True
        )

        data = pd.DataFrame(
            self.records
        )

        data.to_csv(
            output / "simulation_results.csv",
            index=False
        )

        pd.DataFrame(
            self.map_history
        ).to_csv(
            output / "map_history.csv",
            index=False
        )

        pd.DataFrame(
            self.sensor_history
        ).to_csv(
            output / "sensor_history.csv",
            index=False
        )

        np.save(
            output / "final_state.npy",
            self.slam.mean
        )

        np.save(
            output / "covariance_matrix.npy",
            self.slam.sigma
        )

        np.save(
            output / "measurement_covariance.npy",
            self.Q
        )

        mapping_errors = []

        for signature, position in (
            self.slam.get_landmarks().items()
        ):

            if signature in self.actual_landmarks:

                mapping_errors.append(
                    np.linalg.norm(
                        position
                        - self.actual_landmarks[
                            signature
                        ]
                    )
                )

        mapping_rmse = (
            np.sqrt(
                np.mean(
                    np.square(mapping_errors)
                )
            )
            if mapping_errors
            else np.nan
        )

        summary = {

            "algorithm": self.algorithm,

            "trajectory": self.trajectory_type,

            "completed_movements": self.step,

            "odometry_rmse": np.sqrt(
                np.mean(
                    data["odometry_error"] ** 2
                )
            ),

            "ekf_rmse": np.sqrt(
                np.mean(
                    data["ekf_error"] ** 2
                )
            ),

            "mapping_rmse": mapping_rmse,

            "confirmed_landmarks":
                len(self.slam.get_landmarks()),

            "tentative_landmarks":
                len(self.get_tentative()),

            "injected_outliers":
                self.injected_outliers,

            "mean_movement_processing_ms":
                data.loc[
                    data["step"] > 0,
                    "processing_time_ms"
                ].mean()
        }

        pd.DataFrame([
            summary
        ]).to_csv(
            output / "simulation_summary.csv",
            index=False
        )

        self.fig.savefig(
            figures / f"{name}.png",
            dpi=300,
            bbox_inches="tight"
        )

        self.fig.savefig(
            figures / f"{name}.pdf",
            bbox_inches="tight"
        )

        print("\nResults saved to:", output)

        print("Dashboard saved to:", figures)

        print(
            pd.DataFrame([summary])
            .to_string(index=False)
        )

    # ======================================
    # SHOW APPLICATION
    # ======================================

    def show(self):

        plt.show()


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    simulator = AdvancedInteractiveSLAM()

    simulator.show()
