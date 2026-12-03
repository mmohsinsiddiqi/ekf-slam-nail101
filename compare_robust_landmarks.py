
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter
from copy import deepcopy

from nail101.environment import demo_book_dots
from nail101.interface import Control_xy

from trajectory_generator import generate_trajectory
from dynamic_sensor_noise import DynamicSensorNoise

from ekf_slam_project import EKFSLAM
from adaptive_ekf_slam import AdaptiveEKFSLAM
from robust_ekf_slam import RobustAdaptiveEKFSLAM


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

METHODS = [
    "Standard EKF",
    "Adaptive EKF",
    "Robust Adaptive EKF"
]

Q = np.load(
    "results/dynamic/calibration/best_Q.npy"
)

RESULTS = Path(
    "results/dynamic/robust_landmarks"
)

FIGURES = Path(
    "figures/dynamic/robust_landmarks"
)

RESULTS.mkdir(
    parents=True, exist_ok=True
)

FIGURES.mkdir(
    parents=True, exist_ok=True
)


# ==========================================
# GET ROBOT POSE
# ==========================================

def get_pose(env):

    return np.array([
        env.robot.x,
        env.robot.y,
        env.robot.theta
    ], dtype=float)


# ==========================================
# CALCULATE RMSE
# ==========================================

def rmse(errors):

    return float(
        np.sqrt(
            np.mean(np.square(errors))
        )
    ) if len(errors) else np.nan


# ==========================================
# LANDMARK MAPPING ERROR
# ==========================================

def mapping_metrics(slam, actual):

    estimated = slam.get_landmarks()

    errors = []

    for signature, position in estimated.items():

        if signature in actual:

            errors.append(
                np.linalg.norm(
                    position - actual[signature]
                )
            )

    return {

        "mapping_rmse": rmse(errors),

        "landmarks": len(errors),

        "coverage_percent":
            100 * len(errors) / len(actual),

        "complete_map_rmse":
            rmse(errors)
            if len(errors) == len(actual)
            else np.nan
    }


# ==========================================
# RUN ONE PAIRED EXPERIMENT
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

    # Ground-truth landmarks
    actual_landmarks = {}

    for feature in env.map:

        center = feature.shape.centroid

        actual_landmarks[
            float(feature.signature)
        ] = np.array([
            center.x,
            center.y
        ])

    # ======================================
    # INITIALIZE ALL METHODS
    # ======================================

    models = {

        "Standard EKF": EKFSLAM(
            initial_pose=initial_pose.copy(),
            n_landmarks=n_landmarks,
            motion=env.motion,
            Q=Q.copy()
        ),

        "Adaptive EKF": AdaptiveEKFSLAM(
            initial_pose=initial_pose.copy(),
            n_landmarks=n_landmarks,
            motion=env.motion,
            Q=Q.copy()
        ),

        "Robust Adaptive EKF":
            RobustAdaptiveEKFSLAM(
                initial_pose=initial_pose.copy(),
                n_landmarks=n_landmarks,
                motion=env.motion,
                Q=Q.copy(),
                min_observations=3,
                consistency_radius=100.0,
                max_observations=10
            )
    }

    odometry = initial_pose.copy()

    # All methods receive identical observations
    measurements = sensor.apply(
        list(env.sense_round())
    )

    for slam in models.values():

        slam.update(
            deepcopy(measurements)
        )

    odometry_errors = [0.0]

    localization_errors = {
        method: [
            np.linalg.norm(
                initial_pose[:2]
                - slam.get_robot_pose()[:2]
            )
        ]
        for method, slam in models.items()
    }

    processing_times = {
        method: []
        for method in METHODS
    }

    discovery_history = []

    # Record initial landmark discovery
    for method, slam in models.items():

        discovery_history.append({
            "trajectory": trajectory,
            "noise_level": noise_level,
            "seed": seed,
            "method": method,
            "cycle": 0,
            "landmarks":
                slam.initialized_count
        })

    # ======================================
    # EXECUTE ROBOT MOVEMENTS
    # ======================================

    for cycle, control in enumerate(
        controls, start=1
    ):

        env.move(
            Control_xy(*control)
        )

        true_pose = get_pose(env)

        odometry = (
            env.motion.A @ odometry
            + env.motion.B @ control
        )

        odometry_errors.append(
            np.linalg.norm(
                true_pose[:2]
                - odometry[:2]
            )
        )

        # Shared noisy sensor measurements
        measurements = sensor.apply(
            list(env.sense_round())
        )

        for method, slam in models.items():

            observations = deepcopy(
                measurements
            )

            start = perf_counter()

            slam.predict(control)

            slam.update(observations)

            elapsed = (
                perf_counter() - start
            ) * 1000

            processing_times[
                method
            ].append(elapsed)

            error = np.linalg.norm(
                true_pose[:2]
                - slam.get_robot_pose()[:2]
            )

            localization_errors[
                method
            ].append(error)

            discovery_history.append({
                "trajectory": trajectory,
                "noise_level": noise_level,
                "seed": seed,
                "method": method,
                "cycle": cycle,
                "landmarks":
                    slam.initialized_count
            })

    # ======================================
    # COLLECT FINAL RESULTS
    # ======================================

    records = []

    for method, slam in models.items():

        mapping = mapping_metrics(
            slam,
            actual_landmarks
        )

        if hasattr(slam, "adaptive_noise"):

            noise = slam.adaptive_noise

            accepted = noise.accepted_count

            adapted = noise.adapted_count

            rejected = noise.rejected_count

            total = (
                accepted + adapted + rejected
            )

            rejection_rate = (
                100 * rejected / total
                if total else np.nan
            )

        else:

            accepted = slam.correction_count

            adapted = 0

            rejected = 0

            rejection_rate = 0.0

        tentative = (
            len(slam.get_tentative_landmarks())
            if hasattr(
                slam,
                "get_tentative_landmarks"
            )
            else 0
        )

        records.append({

            "trajectory": trajectory,

            "noise_level": noise_level,

            "seed": seed,

            "method": method,

            "odometry_rmse":
                rmse(odometry_errors),

            "localization_rmse":
                rmse(
                    localization_errors[method]
                ),

            "mapping_rmse":
                mapping["mapping_rmse"],

            "complete_map_rmse":
                mapping["complete_map_rmse"],

            "final_error":
                localization_errors[method][-1],

            "landmarks":
                mapping["landmarks"],

            "coverage_percent":
                mapping["coverage_percent"],

            "tentative_landmarks":
                tentative,

            "accepted": accepted,

            "adapted": adapted,

            "rejected": rejected,

            "rejection_rate": rejection_rate,

            "processing_time_ms":
                np.mean(
                    processing_times[method]
                )
        })

    return records, discovery_history


# ==========================================
# SAVE GRAPH
# ==========================================

def save_plot(name):

    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.savefig(
        FIGURES / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close()

    print("Generated:", name)


# ==========================================
# MAIN EXPERIMENT
# ==========================================

def main():

    all_records = []

    all_discovery = []

    total_runs = (
        len(TRAJECTORIES)
        * len(NOISE_LEVELS)
        * len(SEEDS)
    )

    completed = 0

    print("\nROBUST LANDMARK EXPERIMENTS")

    print("\nMeasurement covariance:")

    print(Q)

    for trajectory in TRAJECTORIES:

        for level in NOISE_LEVELS:

            for seed in SEEDS:

                records, discovery = (
                    run_experiment(
                        trajectory,
                        level,
                        seed
                    )
                )

                all_records.extend(records)

                all_discovery.extend(
                    discovery
                )

                completed += 1

                robust = records[2]

                print(
                    f"[{completed}/{total_runs}] | "
                    f"{trajectory} | "
                    f"{level} | "
                    f"Seed={seed} | "
                    f"Robust RMSE="
                    f"{robust['localization_rmse']:.3f} | "
                    f"Mapping="
                    f"{robust['mapping_rmse']:.3f} | "
                    f"Landmarks="
                    f"{robust['landmarks']}/6"
                )

    # ======================================
    # SAVE EXPERIMENTAL RESULTS
    # ======================================

    results = pd.DataFrame(
        all_records
    )

    results.to_csv(
        RESULTS / "robust_results.csv",
        index=False
    )

    discovery = pd.DataFrame(
        all_discovery
    )

    discovery.to_csv(
        RESULTS / "landmark_discovery.csv",
        index=False
    )

    # Summary by trajectory and noise
    summary = results.groupby([
        "trajectory",
        "noise_level",
        "method"
    ]).agg(

        odometry_rmse=(
            "odometry_rmse", "mean"
        ),

        localization_rmse=(
            "localization_rmse", "mean"
        ),

        localization_std=(
            "localization_rmse", "std"
        ),

        mapping_rmse=(
            "mapping_rmse", "mean"
        ),

        complete_map_rmse=(
            "complete_map_rmse", "mean"
        ),

        complete_map_runs=(
            "complete_map_rmse", "count"
        ),

        landmarks=(
            "landmarks", "mean"
        ),

        coverage_percent=(
            "coverage_percent", "mean"
        ),

        rejection_rate=(
            "rejection_rate", "mean"
        ),

        processing_time_ms=(
            "processing_time_ms", "mean"
        )

    ).reset_index()

    summary.to_csv(
        RESULTS / "robust_summary.csv",
        index=False
    )

    # Overall summary across trajectories
    overall = results.groupby([
        "noise_level",
        "method"
    ]).agg(

        odometry_rmse=(
            "odometry_rmse", "mean"
        ),

        localization_rmse=(
            "localization_rmse", "mean"
        ),

        mapping_rmse=(
            "mapping_rmse", "mean"
        ),

        complete_map_rmse=(
            "complete_map_rmse", "mean"
        ),

        complete_map_runs=(
            "complete_map_rmse", "count"
        ),

        landmarks=(
            "landmarks", "mean"
        ),

        coverage_percent=(
            "coverage_percent", "mean"
        ),

        rejection_rate=(
            "rejection_rate", "mean"
        ),

        processing_time_ms=(
            "processing_time_ms", "mean"
        )

    ).reset_index()

    overall.to_csv(
        RESULTS / "overall_summary.csv",
        index=False
    )

    # ======================================
    # PRINT EXPERIMENTAL RESULTS
    # ======================================

    print("\nOVERALL RESULTS")

    print(
        overall.round(4).to_string(
            index=False
        )
    )

    # ======================================
    # PAIRED ALGORITHM COMPARISON
    # ======================================

    keys = [
        "trajectory",
        "noise_level",
        "seed"
    ]

    paired = results.pivot(
        index=keys,
        columns="method",
        values="localization_rmse"
    )

    localization_wins = (
        paired["Robust Adaptive EKF"]
        < paired["Adaptive EKF"]
    ).sum()

    # Fair mapping comparison:
    # only runs where both methods mapped
    # all six landmarks.
    paired_mapping = results.pivot(
        index=keys,
        columns="method",
        values="complete_map_rmse"
    )

    valid = paired_mapping[[
        "Adaptive EKF",
        "Robust Adaptive EKF"
    ]].dropna()

    mapping_wins = (
        valid["Robust Adaptive EKF"]
        < valid["Adaptive EKF"]
    ).sum()

    print("\nPAIRED COMPARISON")

    print(
        f"Robust localization wins: "
        f"{localization_wins}/{len(paired)}"
    )

    print(
        f"Robust mapping wins "
        f"on complete-map pairs: "
        f"{mapping_wins}/{len(valid)}"
    )

    paired.to_csv(
        RESULTS / "paired_localization.csv"
    )

    valid.to_csv(
        RESULTS / "paired_complete_mapping.csv"
    )

    # ======================================
    # GENERATE VISUALIZATIONS
    # ======================================

    colors = [
        "firebrick",
        "royalblue",
        "seagreen"
    ]

    def plot_comparison(
        metric,
        title,
        ylabel,
        name
    ):

        table = overall.pivot(
            index="noise_level",
            columns="method",
            values=metric
        ).reindex(
            NOISE_LEVELS
        )[METHODS]

        ax = table.plot(
            kind="bar",
            figsize=(11, 6),
            color=colors
        )

        ax.set_title(title)

        ax.set_xlabel(
            "Sensor noise condition"
        )

        ax.set_ylabel(ylabel)

        ax.grid(
            axis="y", alpha=0.3
        )

        plt.xticks(rotation=0)

        save_plot(name)

    # Graph 1: Localization accuracy
    plot_comparison(
        "localization_rmse",
        "Localization Robustness Comparison",
        "Mean localization RMSE",
        "robust_localization"
    )

    # Graph 2: Mapping accuracy
    plot_comparison(
        "mapping_rmse",
        "Landmark Mapping Robustness",
        "Mean mapping RMSE of discovered landmarks",
        "robust_mapping"
    )

    # Graph 3: Complete-map accuracy
    plot_comparison(
        "complete_map_rmse",
        "Mapping Accuracy on Complete Maps",
        "Mean complete-map RMSE",
        "robust_complete_mapping"
    )

    # Graph 4: Landmark coverage
    plot_comparison(
        "coverage_percent",
        "Landmark Discovery Coverage",
        "Mean coverage (%)",
        "robust_landmark_coverage"
    )

    # Graph 5: Processing time
    plot_comparison(
        "processing_time_ms",
        "Computational Performance",
        "Mean processing time (ms)",
        "robust_processing_time"
    )

    # Graph 6: Measurement rejection
    plot_comparison(
        "rejection_rate",
        "Measurement Rejection Comparison",
        "Rejected repeat observations (%)",
        "robust_rejection_rate"
    )

    # Graphs 7-10:
    # Landmark discovery under high noise
    for trajectory in TRAJECTORIES:

        data = discovery[
            (discovery["trajectory"] == trajectory)
            & (discovery["noise_level"] == "high")
        ]

        discovery_mean = data.groupby([
            "cycle",
            "method"
        ])["landmarks"].mean().unstack()

        ax = discovery_mean[METHODS].plot(
            figsize=(10, 6),
            color=colors,
            linewidth=2
        )

        ax.set_xlabel(
            "Simulation cycle"
        )

        ax.set_ylabel(
            "Mean discovered landmarks"
        )

        ax.set_ylim(0, 6.5)

        ax.set_title(
            f"{trajectory.capitalize()} "
            f"Landmark Discovery Under High Noise"
        )

        ax.grid(alpha=0.3)

        save_plot(
            f"{trajectory}_robust_discovery"
        )

    print("\nResults saved to:", RESULTS)

    print("Figures saved to:", FIGURES)

    print(
        "\nRobust landmark experiments "
        "completed successfully."
    )


if __name__ == "__main__":

    main()
