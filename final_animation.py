
import argparse
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import imageio_ffmpeg

from pathlib import Path
from copy import deepcopy

from matplotlib.animation import (
    FuncAnimation,
    PillowWriter,
    FFMpegWriter
)

from matplotlib.patches import Ellipse

from nail101.environment import demo_book_dots
from nail101.interface import Control_xy

from trajectory_generator import generate_trajectory
from dynamic_sensor_noise import DynamicSensorNoise

from ekf_slam_project import EKFSLAM
from adaptive_ekf_slam import AdaptiveEKFSLAM
from robust_ekf_slam import RobustAdaptiveEKFSLAM


# ==========================================
# CONFIGURATION
# ==========================================

plt.rcParams["animation.ffmpeg_path"] = (
    imageio_ffmpeg.get_ffmpeg_exe()
)

OUTPUT = Path(
    "figures/dynamic/final_animations"
)

RESULTS = Path(
    "results/dynamic/final_animations"
)

OUTPUT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

METHODS = [
    "Standard EKF-SLAM",
    "Adaptive EKF-SLAM",
    "Robust Adaptive EKF-SLAM"
]

COLORS = {
    METHODS[0]: "firebrick",
    METHODS[1]: "royalblue",
    METHODS[2]: "seagreen"
}

NOISE_COLORS = {
    "normal": "green",
    "low": "olive",
    "medium": "darkorange",
    "high": "firebrick"
}

SCENARIOS = {
    "constant_normal": [
        "normal", "normal", "normal", "normal"
    ],
    "constant_high": [
        "high", "high", "high", "high"
    ],
    "increasing_noise": [
        "normal", "low", "medium", "high"
    ],
    "decreasing_noise": [
        "high", "medium", "low", "normal"
    ],
    "sudden_changes": [
        "normal", "high", "normal", "high"
    ]
}

Q = np.load(
    "results/dynamic/calibration/best_Q.npy"
)


# ==========================================
# UTILITY FUNCTIONS
# ==========================================

def get_pose(env):

    return np.array([
        env.robot.x,
        env.robot.y,
        env.robot.theta
    ], dtype=float)


def rmse(errors):

    if len(errors) == 0:
        return np.nan

    return float(
        np.sqrt(
            np.mean(np.square(errors))
        )
    )


# ==========================================
# DRAW UNCERTAINTY ELLIPSE
# ==========================================

def draw_ellipse(ax, center, covariance, color):

    covariance = (
        covariance + covariance.T
    ) / 2

    values, vectors = np.linalg.eigh(
        covariance
    )

    values = np.maximum(values, 0)

    order = np.argsort(values)[::-1]

    values = values[order]
    vectors = vectors[:, order]

    angle = np.degrees(
        np.arctan2(
            vectors[1, 0],
            vectors[0, 0]
        )
    )

    width, height = (
        2 * np.sqrt(5.991 * values)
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


# ==========================================
# SIMULATE ALL THREE ALGORITHMS
# ==========================================

def simulate(trajectory, scenario, seed):

    np.random.seed(seed)

    env = demo_book_dots()

    initial_pose = get_pose(env)

    n_landmarks = len(env.map)

    controls = generate_trajectory(
        trajectory_type=trajectory,
        initial_position=initial_pose[:2],
        seed=seed
    )

    total_steps = len(controls)

    sensor = DynamicSensorNoise(
        level=SCENARIOS[scenario][0],
        seed=seed + 10000
    )

    # --------------------------------------
    # Standard EKF-SLAM
    # --------------------------------------

    standard = EKFSLAM(
        initial_pose=initial_pose.copy(),
        n_landmarks=n_landmarks,
        motion=env.motion,
        Q=Q.copy()
    )

    # --------------------------------------
    # Adaptive EKF-SLAM
    # --------------------------------------

    adaptive = AdaptiveEKFSLAM(
        initial_pose=initial_pose.copy(),
        n_landmarks=n_landmarks,
        motion=env.motion,
        Q=Q.copy()
    )

    # --------------------------------------
    # Robust Adaptive EKF-SLAM
    # --------------------------------------

    robust = RobustAdaptiveEKFSLAM(
        initial_pose=initial_pose.copy(),
        n_landmarks=n_landmarks,
        motion=env.motion,
        Q=Q.copy(),
        min_observations=3,
        consistency_radius=100.0,
        max_observations=10
    )

    models = {
        METHODS[0]: standard,
        METHODS[1]: adaptive,
        METHODS[2]: robust
    }

    # Ground-truth landmark coordinates
    actual_landmarks = {}

    for feature in env.map:

        center = feature.shape.centroid

        actual_landmarks[
            float(feature.signature)
        ] = np.array([
            center.x,
            center.y
        ])

    odometry = initial_pose.copy()

    frames = []
    records = []

    # ======================================
    # RECORD SIMULATION FRAME
    # ======================================

    def snapshot(step, level, observations):

        actual = get_pose(env)

        frame = {
            "step": step,
            "noise_level": level,
            "actual_pose": actual.copy(),
            "odometry": odometry.copy(),
            "measurements": deepcopy(observations),
            "models": {}
        }

        for method, slam in models.items():

            pose = slam.get_robot_pose()

            landmarks = {
                signature: np.asarray(position).copy()
                for signature, position
                in slam.get_landmarks().items()
            }

            tentative = (
                slam.get_tentative_landmarks()
                if hasattr(
                    slam,
                    "get_tentative_landmarks"
                )
                else {}
            )

            covariances = {}

            for signature in landmarks:

                slot = slam.landmark_slots[
                    signature
                ]

                index = 3 + 3 * slot

                covariances[signature] = (
                    slam.sigma[
                        index:index + 2,
                        index:index + 2
                    ].copy()
                )

            if hasattr(slam, "adaptive_noise"):

                stats = slam.adaptive_noise

                accepted = stats.accepted_count
                adapted = stats.adapted_count
                rejected = stats.rejected_count

            else:

                accepted = slam.correction_count
                adapted = 0
                rejected = 0

            localization_error = np.linalg.norm(
                actual[:2] - pose[:2]
            )

            mapping_errors = [

                np.linalg.norm(
                    position
                    - actual_landmarks[signature]
                )

                for signature, position
                in landmarks.items()

                if signature in actual_landmarks
            ]

            mapping_rmse = rmse(mapping_errors)

            frame["models"][method] = {

                "pose": pose.copy(),

                "landmarks": landmarks,

                "tentative": deepcopy(tentative),

                "covariances": covariances,

                "robot_covariance":
                    slam.sigma[:2, :2].copy(),

                "error": localization_error,

                "mapping_rmse": mapping_rmse,

                "accepted": accepted,

                "adapted": adapted,

                "rejected": rejected
            }

            records.append({

                "step": step,

                "trajectory": trajectory,

                "scenario": scenario,

                "seed": seed,

                "noise_level": level,

                "method": method,

                "localization_error":
                    localization_error,

                "odometry_error":
                    np.linalg.norm(
                        actual[:2]
                        - odometry[:2]
                    ),

                "mapping_rmse":
                    mapping_rmse,

                "confirmed_landmarks":
                    len(landmarks),

                "tentative_landmarks":
                    len(tentative),

                "accepted": accepted,

                "adapted": adapted,

                "rejected": rejected
            })

        frames.append(frame)

    # ======================================
    # INITIAL SENSOR OBSERVATIONS
    # ======================================

    observations = sensor.apply(
        list(env.sense_round())
    )

    for slam in models.values():

        slam.update(
            deepcopy(observations)
        )

    snapshot(
        0,
        SCENARIOS[scenario][0],
        observations
    )

    # ======================================
    # EXECUTE ROBOT MOVEMENTS
    # ======================================

    for step, control in enumerate(
        controls,
        start=1
    ):

        segment = min(
            int(
                4 * (step - 1) / total_steps
            ),
            3
        )

        level = SCENARIOS[scenario][segment]

        sensor.set_level(level)

        env.move(
            Control_xy(*control)
        )

        odometry = (
            env.motion.A @ odometry
            + env.motion.B @ control
        )

        observations = sensor.apply(
            list(env.sense_round())
        )

        # Identical observations for all methods
        for slam in models.values():

            slam.predict(control)

            slam.update(
                deepcopy(observations)
            )

        snapshot(
            step,
            level,
            observations
        )

        print(
            f"Simulation cycle "
            f"{step}/{total_steps} | "
            f"Noise: {level}"
        )

    return (
        frames,
        actual_landmarks,
        pd.DataFrame(records)
    )


# ==========================================
# EXPORT ANIMATION
# ==========================================

def export_animation(
    trajectory,
    scenario,
    seed,
    fps,
    output_format
):

    frames, actual_landmarks, results = (
        simulate(
            trajectory,
            scenario,
            seed
        )
    )

    total_steps = len(frames) - 1

    name = (
        f"{trajectory}_"
        f"{scenario}_"
        f"seed_{seed}"
    )

    results.to_csv(
        RESULTS / f"{name}.csv",
        index=False
    )

    # ======================================
    # CREATE FIGURE
    # ======================================

    fig = plt.figure(
        figsize=(16, 11)
    )

    grid = fig.add_gridspec(
        3,
        2,
        height_ratios=[
            1, 1, 0.65
        ]
    )

    ax_environment = fig.add_subplot(
        grid[0, 0]
    )

    model_axes = {

        METHODS[0]:
            fig.add_subplot(grid[0, 1]),

        METHODS[1]:
            fig.add_subplot(grid[1, 0]),

        METHODS[2]:
            fig.add_subplot(grid[1, 1])
    }

    ax_error = fig.add_subplot(
        grid[2, :]
    )

    fig.subplots_adjust(
        left=0.06,
        right=0.97,
        top=0.88,
        bottom=0.07,
        hspace=0.42,
        wspace=0.20
    )

    # ======================================
    # DETERMINE COMMON MAP LIMITS
    # ======================================

    positions = []

    for frame in frames:

        positions.append(
            frame["actual_pose"][:2]
        )

        positions.append(
            frame["odometry"][:2]
        )

        for method in METHODS:

            model = frame["models"][method]

            positions.append(
                model["pose"][:2]
            )

            positions.extend(
                model["landmarks"].values()
            )

            positions.extend(
                model["tentative"].values()
            )

    positions.extend(
        actual_landmarks.values()
    )

    positions = np.asarray(positions)

    x_limits = (
        min(-50, positions[:, 0].min() - 30),
        max(655, positions[:, 0].max() + 30)
    )

    y_limits = (
        min(-50, positions[:, 1].min() - 30),
        max(500, positions[:, 1].max() + 30)
    )

    max_error = max(
        5.0,
        results["localization_error"].max(),
        results["odometry_error"].max()
    )

    # ======================================
    # COMMON MAP SETTINGS
    # ======================================

    def configure_map(ax):

        ax.set_xlim(*x_limits)

        ax.set_ylim(*y_limits)

        ax.set_aspect("equal")

        ax.grid(alpha=0.2)

        ax.set_xlabel("X position")

        ax.set_ylabel("Y position")

    # ======================================
    # UPDATE ANIMATION FRAME
    # ======================================

    def update(index):

        frame = frames[index]

        history = frames[:index + 1]

        level = frame["noise_level"]

        actual_path = np.array([
            item["actual_pose"][:2]
            for item in history
        ])

        odometry_path = np.array([
            item["odometry"][:2]
            for item in history
        ])

        # ==================================
        # ACTUAL ENVIRONMENT
        # ==================================

        ax_environment.clear()

        ax_environment.plot(
            actual_path[:, 0],
            actual_path[:, 1],
            color="green",
            linewidth=2,
            label="Actual trajectory"
        )

        robot = frame["actual_pose"]

        ax_environment.scatter(
            robot[0],
            robot[1],
            marker="^",
            color="green",
            s=100,
            zorder=5
        )

        for signature, position in (
            actual_landmarks.items()
        ):

            ax_environment.scatter(
                position[0],
                position[1],
                color="black",
                s=45
            )

            ax_environment.annotate(
                f"L{signature}",
                position,
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8
            )

        # Draw sensor measurements
        for observation in frame["measurements"]:

            r, phi, signature = observation

            if signature is None:

                continue

            if not np.all(
                np.isfinite([r, phi])
            ) or r <= 0:

                continue

            angle = robot[2] + phi

            endpoint = np.array([

                robot[0] + r * np.cos(angle),

                robot[1] + r * np.sin(angle)
            ])

            ax_environment.plot(
                [robot[0], endpoint[0]],
                [robot[1], endpoint[1]],
                color=NOISE_COLORS[level],
                alpha=0.35,
                linestyle="--"
            )

        configure_map(ax_environment)

        ax_environment.set_title(
            "Actual Environment"
        )

        ax_environment.legend(
            loc="upper right",
            fontsize=8
        )

        # ==================================
        # DRAW ALL THREE EKF ALGORITHMS
        # ==================================

        for method, ax in model_axes.items():

            ax.clear()

            color = COLORS[method]

            model = frame["models"][method]

            path = np.array([

                item["models"][method]["pose"][:2]

                for item in history
            ])

            # Actual trajectory
            ax.plot(
                actual_path[:, 0],
                actual_path[:, 1],
                color="green",
                alpha=0.6,
                linestyle=":",
                label="Actual"
            )

            # Odometry trajectory
            ax.plot(
                odometry_path[:, 0],
                odometry_path[:, 1],
                color="gray",
                linestyle="--",
                label="Odometry"
            )

            # Estimated EKF trajectory
            ax.plot(
                path[:, 0],
                path[:, 1],
                color=color,
                linewidth=2,
                label="Estimated"
            )

            pose = model["pose"]

            ax.scatter(
                pose[0],
                pose[1],
                marker="^",
                color=color,
                s=90,
                zorder=5
            )

            draw_ellipse(
                ax,
                pose[:2],
                model["robot_covariance"],
                color
            )

            # Actual landmark references
            for position in actual_landmarks.values():

                ax.scatter(
                    position[0],
                    position[1],
                    facecolors="none",
                    edgecolors="gray",
                    s=45
                )

            # Confirmed landmarks
            for signature, position in (
                model["landmarks"].items()
            ):

                ax.scatter(
                    position[0],
                    position[1],
                    marker="x",
                    color=color,
                    s=70
                )

                ax.annotate(
                    f"L{signature}",
                    position,
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=7,
                    color=color
                )

                draw_ellipse(
                    ax,
                    position,
                    model["covariances"][signature],
                    color
                )

            # Tentative landmarks
            for signature, position in (
                model["tentative"].items()
            ):

                ax.scatter(
                    position[0],
                    position[1],
                    facecolors="none",
                    edgecolors="darkorange",
                    s=90,
                    linewidths=2
                )

                ax.annotate(
                    f"T{signature}",
                    position,
                    xytext=(5, 5),
                    textcoords="offset points",
                    color="darkorange",
                    fontsize=8
                )

            confirmed = len(
                model["landmarks"]
            )

            tentative = len(
                model["tentative"]
            )

            errors = [

                item["models"][method]["error"]

                for item in history
            ]

            ax.set_title(

                f"{method}\n"

                f"RMSE: {rmse(errors):.2f} | "

                f"Confirmed: "
                f"{confirmed}/{len(actual_landmarks)} | "

                f"Tentative: {tentative}",

                fontsize=11
            )

            configure_map(ax)

            ax.legend(
                loc="upper right",
                fontsize=7
            )

        # ==================================
        # LOCALIZATION ERROR COMPARISON
        # ==================================

        ax_error.clear()

        steps = np.arange(
            index + 1
        )

        odometry_errors = [

            np.linalg.norm(
                item["actual_pose"][:2]
                - item["odometry"][:2]
            )

            for item in history
        ]

        ax_error.plot(
            steps,
            odometry_errors,
            color="gray",
            linestyle="--",
            label="Odometry"
        )

        for method in METHODS:

            errors = [

                item["models"][method]["error"]

                for item in history
            ]

            ax_error.plot(
                steps,
                errors,
                color=COLORS[method],
                linewidth=2,
                label=method
            )

        # Mark changing noise conditions
        for i in range(1, index + 1):

            if (
                frames[i]["noise_level"]
                != frames[i - 1]["noise_level"]
            ):

                ax_error.axvline(
                    i,
                    color=NOISE_COLORS[
                        frames[i]["noise_level"]
                    ],
                    linestyle=":",
                    alpha=0.7
                )

        ax_error.set_xlim(
            0, max(1, total_steps)
        )

        ax_error.set_ylim(
            0, max_error * 1.15
        )

        ax_error.set_title(
            "Localization Error Evolution"
        )

        ax_error.set_xlabel(
            "Simulation movement"
        )

        ax_error.set_ylabel(
            "Position error"
        )

        ax_error.legend(
            loc="upper left",
            fontsize=8,
            ncol=2
        )

        ax_error.grid(alpha=0.2)

        # ==================================
        # MAIN ANIMATION TITLE
        # ==================================

        fig.suptitle(

            "COMPARATIVE EKF-SLAM SIMULATION\n"

            f"Trajectory: {trajectory.capitalize()} | "

            f"Scenario: {scenario.replace('_', ' ')} | "

            f"Noise: {level.upper()} | "

            f"Movement: {index}/{total_steps}",

            fontsize=15,

            fontweight="bold"
        )

        print(
            f"Rendering frame "
            f"{index}/{total_steps}"
        )

        return []

    # ======================================
    # GENERATE ANIMATION
    # ======================================

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        init_func=lambda: update(0),
        interval=1000 / fps,
        repeat=False,
        blit=False,
        cache_frame_data=False
    )

    # --------------------------------------
    # GIF EXPORT
    # --------------------------------------

    if output_format in ["gif", "both"]:

        gif_path = OUTPUT / f"{name}.gif"

        animation.save(
            gif_path,
            writer=PillowWriter(
                fps=fps
            ),
            dpi=90
        )

        print(
            "\nGIF saved:",
            gif_path
        )

    # --------------------------------------
    # MP4 EXPORT
    # --------------------------------------

    if output_format in ["mp4", "both"]:

        mp4_path = OUTPUT / f"{name}.mp4"

        animation.save(

            mp4_path,

            writer=FFMpegWriter(
                fps=fps,
                bitrate=3000,
                codec="libx264",
                extra_args=[
                    "-pix_fmt",
                    "yuv420p"
                ]
            ),

            dpi=120
        )

        print(
            "\nMP4 saved:",
            mp4_path
        )

    # --------------------------------------
    # SAVE FINAL FRAME
    # --------------------------------------

    update(total_steps)

    final_path = OUTPUT / f"{name}_final.png"

    fig.savefig(
        final_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        "\nFinal frame saved:",
        final_path
    )

    # ======================================
    # FINAL EXPERIMENTAL SUMMARY
    # ======================================

    summary = results.groupby(
        "method"
    ).agg(

        localization_rmse=(
            "localization_error",
            lambda x: rmse(x)
        ),

        final_error=(
            "localization_error",
            "last"
        ),

        mapping_rmse=(
            "mapping_rmse",
            lambda x: x.iloc[-1]
        ),

        confirmed_landmarks=(
            "confirmed_landmarks",
            "last"
        ),

        tentative_landmarks=(
            "tentative_landmarks",
            "last"
        ),

        accepted=(
            "accepted",
            "last"
        ),

        adapted=(
            "adapted",
            "last"
        ),

        rejected=(
            "rejected",
            "last"
        )

    ).reset_index()

    summary.to_csv(
        RESULTS / f"{name}_summary.csv",
        index=False
    )

    print("\nFINAL ANIMATION RESULTS")

    print(
        summary.round(4)
        .to_string(index=False)
    )

    print(
        "\nFigures saved to:",
        OUTPUT
    )

    print(
        "Results saved to:",
        RESULTS
    )

    print(
        "\nAnimation export completed successfully."
    )


# ==========================================
# COMMAND-LINE ARGUMENTS
# ==========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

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

    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS),
        default="increasing_noise"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=5
    )

    parser.add_argument(
        "--format",
        choices=[
            "gif",
            "mp4",
            "both"
        ],
        default="both"
    )

    args = parser.parse_args()

    if args.fps <= 0:

        parser.error(
            "--fps must be positive"
        )

    export_animation(
        trajectory=args.trajectory,
        scenario=args.scenario,
        seed=args.seed,
        fps=args.fps,
        output_format=args.format
    )
