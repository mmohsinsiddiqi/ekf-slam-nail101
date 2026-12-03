
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter

from nail101.environment import demo_book_dots
from nail101.interface import Control_xy

from trajectory_generator import generate_trajectory
from dynamic_sensor_noise import DynamicSensorNoise
from ekf_slam_project import EKFSLAM
from adaptive_ekf_slam import AdaptiveEKFSLAM


# ==========================================
# EXPERIMENT CONFIGURATION
# ==========================================

TRAJECTORIES = [
    "rectangle",
    "circle",
    "zigzag",
    "random"
]

NOISE_LEVELS = [
    "normal",
    "low",
    "medium",
    "high"
]

SEEDS = [201, 202, 203, 204, 205]

Q = np.load(
    "results/dynamic/calibration/best_Q.npy"
)

RESULTS = Path(
    "results/dynamic/comparative_robustness"
)

FIGURES = Path(
    "figures/dynamic/comparative_robustness"
)

RESULTS.mkdir(
    parents=True, exist_ok=True
)

FIGURES.mkdir(
    parents=True, exist_ok=True
)


# ==========================================
# ROBOT POSE
# ==========================================

def get_pose(env):

    return np.array([
        env.robot.x,
        env.robot.y,
        env.robot.theta
    ], dtype=float)


# ==========================================
# LANDMARK MAPPING ERROR
# ==========================================

def mapping_rmse(slam, actual):

    estimated = slam.get_landmarks()

    errors = []

    for signature, position in estimated.items():

        if signature in actual:

            error = np.linalg.norm(
                position - actual[signature]
            )

            errors.append(error)

    if not errors:
        return np.nan

    return np.sqrt(
        np.mean(np.square(errors))
    )


# ==========================================
# RUN COMPARATIVE EXPERIMENT
# ==========================================

def run_experiment(
    trajectory,
    noise_level,
    seed
):

    np.random.seed(seed)

    env = demo_book_dots()

    initial_pose = get_pose(env)

    n_landmarks = len(env.map)

    sensor = DynamicSensorNoise(
        level=noise_level,
        seed=seed + 10000
    )

    controls = generate_trajectory(
        trajectory_type=trajectory,
        initial_position=initial_pose[:2],
        seed=seed
    )

    # --------------------------------------
    # Standard EKF-SLAM
    # --------------------------------------

    standard = EKFSLAM(
        initial_pose=initial_pose,
        n_landmarks=n_landmarks,
        motion=env.motion,
        Q=Q.copy()
    )

    # --------------------------------------
    # Adaptive EKF-SLAM
    # --------------------------------------

    adaptive = AdaptiveEKFSLAM(
        initial_pose=initial_pose,
        n_landmarks=n_landmarks,
        motion=env.motion,
        Q=Q.copy()
    )

    odometry = initial_pose.copy()

    # Ground-truth landmark positions
    actual_landmarks = {}

    for feature in env.map:

        center = feature.shape.centroid

        actual_landmarks[
            float(feature.signature)
        ] = np.array([
            center.x,
            center.y
        ])

    # --------------------------------------
    # Initial sensor observations
    # --------------------------------------

    measurements = sensor.apply(
        list(env.sense_round())
    )

    standard.update(measurements)
    adaptive.update(measurements)

    odometry_errors = [0.0]
    standard_errors = [0.0]
    adaptive_errors = [0.0]

    standard_times = []
    adaptive_times = []

    # --------------------------------------
    # Execute identical movement sequence
    # --------------------------------------

    for control in controls:

        # Move actual robot
        env.move(
            Control_xy(*control)
        )

        true_pose = get_pose(env)

        # Update odometry
        odometry = (
            env.motion.A @ odometry
            + env.motion.B @ control
        )

        # Generate shared sensor observations
        measurements = sensor.apply(
            list(env.sense_round())
        )

        # Standard EKF-SLAM
        start = perf_counter()

        standard.predict(control)

        standard.update(measurements)

        standard_times.append(
            (perf_counter() - start) * 1000
        )

        # Adaptive EKF-SLAM
        start = perf_counter()

        adaptive.predict(control)

        adaptive.update(measurements)

        adaptive_times.append(
            (perf_counter() - start) * 1000
        )

        # Calculate robot localization errors
        odometry_errors.append(
            np.linalg.norm(
                true_pose[:2]
                - odometry[:2]
            )
        )

        standard_errors.append(
            np.linalg.norm(
                true_pose[:2]
                - standard.get_robot_pose()[:2]
            )
        )

        adaptive_errors.append(
            np.linalg.norm(
                true_pose[:2]
                - adaptive.get_robot_pose()[:2]
            )
        )

    # ======================================
    # CALCULATE PERFORMANCE METRICS
    # ======================================

    odometry_rmse = np.sqrt(
        np.mean(np.square(odometry_errors))
    )

    standard_rmse = np.sqrt(
        np.mean(np.square(standard_errors))
    )

    adaptive_rmse = np.sqrt(
        np.mean(np.square(adaptive_errors))
    )

    standard_mapping = mapping_rmse(
        standard,
        actual_landmarks
    )

    adaptive_mapping = mapping_rmse(
        adaptive,
        actual_landmarks
    )

    stats = adaptive.adaptive_noise

    total = (
        stats.accepted_count
        + stats.adapted_count
        + stats.rejected_count
    )

    rejection_rate = (
        100 * stats.rejected_count / total
        if total else 0.0
    )

    adaptation_rate = (
        100 * stats.adapted_count / total
        if total else 0.0
    )

    injected_outliers = sum(
        record["outlier"]
        for record in sensor.history
    )

    injected_rate = (
        100 * injected_outliers
        / len(sensor.history)
        if sensor.history else 0.0
    )

    improvement = (
        100 * (
            standard_rmse - adaptive_rmse
        ) / standard_rmse
        if standard_rmse > 0 else np.nan
    )

    return {

        "trajectory": trajectory,
        "noise_level": noise_level,
        "seed": seed,

        "odometry_rmse": odometry_rmse,

        "standard_rmse": standard_rmse,

        "adaptive_rmse": adaptive_rmse,

        "standard_mapping_rmse":
            standard_mapping,

        "adaptive_mapping_rmse":
            adaptive_mapping,

        "standard_final_error":
            standard_errors[-1],

        "adaptive_final_error":
            adaptive_errors[-1],

        "standard_landmarks":
            standard.initialized_count,

        "adaptive_landmarks":
            adaptive.initialized_count,

        "accepted":
            stats.accepted_count,

        "adapted":
            stats.adapted_count,

        "rejected":
            stats.rejected_count,

        "rejection_rate":
            rejection_rate,

        "adaptation_rate":
            adaptation_rate,

        "injected_outliers":
            injected_outliers,

        "injected_outlier_rate":
            injected_rate,

        "standard_time_ms":
            np.mean(standard_times),

        "adaptive_time_ms":
            np.mean(adaptive_times),

        "improvement_percent":
            improvement
    }


# ==========================================
# EXECUTE EXPERIMENTS
# ==========================================

def main():

    records = []

    total_runs = (
        len(TRAJECTORIES)
        * len(NOISE_LEVELS)
        * len(SEEDS)
    )

    completed = 0

    print("\nCOMPARATIVE ROBUSTNESS EXPERIMENT")

    print("\nCalibrated covariance:")

    print(Q)

    for trajectory in TRAJECTORIES:

        for level in NOISE_LEVELS:

            for seed in SEEDS:

                result = run_experiment(
                    trajectory,
                    level,
                    seed
                )

                records.append(result)

                completed += 1

                print(
                    f"[{completed}/{total_runs}] | "
                    f"{trajectory} | "
                    f"{level} | "
                    f"Seed={seed} | "
                    f"Standard="
                    f"{result['standard_rmse']:.3f} | "
                    f"Adaptive="
                    f"{result['adaptive_rmse']:.3f} | "
                    f"Improvement="
                    f"{result['improvement_percent']:.2f}%"
                )

    # ======================================
    # SAVE INDIVIDUAL RESULTS
    # ======================================

    results = pd.DataFrame(records)

    results.to_csv(
        RESULTS / "comparative_results.csv",
        index=False
    )

    # ======================================
    # GROUP RESULTS
    # ======================================

    summary = results.groupby([
        "trajectory",
        "noise_level"
    ]).agg(

        odometry_rmse=(
            "odometry_rmse", "mean"
        ),

        standard_rmse=(
            "standard_rmse", "mean"
        ),

        adaptive_rmse=(
            "adaptive_rmse", "mean"
        ),

        standard_rmse_std=(
            "standard_rmse", "std"
        ),

        adaptive_rmse_std=(
            "adaptive_rmse", "std"
        ),

        standard_mapping_rmse=(
            "standard_mapping_rmse", "mean"
        ),

        adaptive_mapping_rmse=(
            "adaptive_mapping_rmse", "mean"
        ),

        rejection_rate=(
            "rejection_rate", "mean"
        ),

        adaptation_rate=(
            "adaptation_rate", "mean"
        ),

        injected_outlier_rate=(
            "injected_outlier_rate", "mean"
        ),

        standard_landmarks=(
            "standard_landmarks", "mean"
        ),

        adaptive_landmarks=(
            "adaptive_landmarks", "mean"
        ),

        standard_time_ms=(
            "standard_time_ms", "mean"
        ),

        adaptive_time_ms=(
            "adaptive_time_ms", "mean"
        )

    ).reset_index()

    summary["localization_improvement"] = (
        100 * (
            summary["standard_rmse"]
            - summary["adaptive_rmse"]
        ) / summary["standard_rmse"].replace(
            0, np.nan
        )
    )

    summary["mapping_improvement"] = (
        100 * (
            summary["standard_mapping_rmse"]
            - summary["adaptive_mapping_rmse"]
        ) / summary[
            "standard_mapping_rmse"
        ].replace(0, np.nan)
    )

    summary.to_csv(
        RESULTS / "comparative_summary.csv",
        index=False
    )

    print("\nEXPERIMENTAL SUMMARY")

    print(
        summary.round(4).to_string(index=False)
    )

    # ======================================
    # GENERATE VISUALIZATIONS
    # ======================================

    def save_plot(name):

        plt.tight_layout()

        plt.savefig(
            FIGURES / f"{name}.png",
            dpi=300
        )

        plt.savefig(
            FIGURES / f"{name}.pdf"
        )

        plt.close()

        print("Generated:", name)

    # --------------------------------------
    # Graphs 1–4:
    # Localization accuracy per trajectory
    # --------------------------------------

    for trajectory in TRAJECTORIES:

        data = summary[
            summary["trajectory"] == trajectory
        ].set_index(
            "noise_level"
        ).reindex(NOISE_LEVELS)

        plt.figure(figsize=(10, 6))

        plt.plot(
            NOISE_LEVELS,
            data["odometry_rmse"],
            marker="o",
            linestyle="--",
            color="gray",
            label="Odometry"
        )

        plt.plot(
            NOISE_LEVELS,
            data["standard_rmse"],
            marker="s",
            color="firebrick",
            label="Standard EKF-SLAM"
        )

        plt.plot(
            NOISE_LEVELS,
            data["adaptive_rmse"],
            marker="o",
            color="royalblue",
            label="Adaptive EKF-SLAM"
        )

        plt.xlabel("Sensor noise condition")

        plt.ylabel("Mean localization RMSE")

        plt.title(
            f"{trajectory.capitalize()} "
            f"Trajectory: Noise Robustness"
        )

        plt.legend()

        plt.grid(alpha=0.3)

        save_plot(
            f"{trajectory}_robustness"
        )

    # --------------------------------------
    # Graph 5:
    # Overall localization comparison
    # --------------------------------------

    overall = summary.groupby(
        "noise_level"
    ).mean(
        numeric_only=True
    ).reindex(NOISE_LEVELS)

    ax = overall[[
        "odometry_rmse",
        "standard_rmse",
        "adaptive_rmse"
    ]].plot(
        kind="bar",
        figsize=(11, 6),
        color=[
            "gray",
            "firebrick",
            "royalblue"
        ]
    )

    ax.set_title(
        "Overall Localization Robustness"
    )

    ax.set_ylabel("Mean RMSE")

    ax.set_xlabel("Sensor noise condition")

    ax.legend([
        "Odometry",
        "Standard EKF-SLAM",
        "Adaptive EKF-SLAM"
    ])

    plt.xticks(rotation=0)

    ax.grid(axis="y", alpha=0.3)

    save_plot(
        "overall_localization_robustness"
    )

    # --------------------------------------
    # Graph 6:
    # Landmark mapping comparison
    # --------------------------------------

    ax = overall[[
        "standard_mapping_rmse",
        "adaptive_mapping_rmse"
    ]].plot(
        kind="bar",
        figsize=(10, 6),
        color=[
            "firebrick",
            "royalblue"
        ]
    )

    ax.set_title(
        "Landmark Mapping Robustness"
    )

    ax.set_ylabel("Mean mapping RMSE")

    ax.set_xlabel("Sensor noise condition")

    ax.legend([
        "Standard EKF-SLAM",
        "Adaptive EKF-SLAM"
    ])

    plt.xticks(rotation=0)

    ax.grid(axis="y", alpha=0.3)

    save_plot(
        "overall_mapping_robustness"
    )

    # --------------------------------------
    # Graph 7:
    # Adaptive measurement decisions
    # --------------------------------------

    plt.figure(figsize=(10, 6))

    plt.plot(
        NOISE_LEVELS,
        overall["rejection_rate"],
        marker="o",
        color="firebrick",
        label="Rejected repeat observations"
    )

    plt.plot(
        NOISE_LEVELS,
        overall["adaptation_rate"],
        marker="s",
        color="darkorange",
        label="Adapted repeat observations"
    )

    plt.xlabel("Sensor noise condition")

    plt.ylabel("Percentage of evaluated observations")

    plt.title(
        "Adaptive Measurement Response"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    save_plot(
        "adaptive_measurement_response"
    )

    # --------------------------------------
    # Graph 8:
    # Computational performance
    # --------------------------------------

    ax = overall[[
        "standard_time_ms",
        "adaptive_time_ms"
    ]].plot(
        kind="bar",
        figsize=(10, 6),
        color=[
            "firebrick",
            "royalblue"
        ]
    )

    ax.set_title(
        "Computational Performance"
    )

    ax.set_ylabel(
        "Mean processing time per cycle (ms)"
    )

    ax.set_xlabel(
        "Sensor noise condition"
    )

    ax.legend([
        "Standard EKF-SLAM",
        "Adaptive EKF-SLAM"
    ])

    plt.xticks(rotation=0)

    ax.grid(axis="y", alpha=0.3)

    save_plot(
        "computational_performance"
    )

    # ======================================
    # FINAL SUMMARY
    # ======================================

    overall.to_csv(
        RESULTS / "overall_summary.csv"
    )

    print("\nOVERALL RESULTS")

    print(
        overall.round(4).to_string()
    )

    wins = (
        results["adaptive_rmse"]
        < results["standard_rmse"]
    ).sum()

    print(
        f"\nAdaptive EKF achieved lower RMSE "
        f"in {wins}/{len(results)} runs."
    )

    print("\nResults saved to:", RESULTS)

    print("Figures saved to:", FIGURES)

    print(
        "\nComparative robustness experiments "
        "completed successfully."
    )


if __name__ == "__main__":

    main()
