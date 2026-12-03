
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
# FINAL EXPERIMENT CONFIGURATION
# ==========================================

TRAJECTORIES = [
    "rectangle",
    "circle",
    "zigzag",
    "random"
]

SEEDS = list(range(301, 311))

SCENARIOS = {

    "constant_normal": [
        "normal", "normal",
        "normal", "normal"
    ],

    "constant_high": [
        "high", "high",
        "high", "high"
    ],

    "increasing_noise": [
        "normal", "low",
        "medium", "high"
    ],

    "decreasing_noise": [
        "high", "medium",
        "low", "normal"
    ],

    "sudden_changes": [
        "normal", "high",
        "normal", "high"
    ]
}

METHODS = [
    "Standard EKF",
    "Adaptive EKF",
    "Robust Adaptive EKF"
]

Q = np.load(
    "results/dynamic/calibration/best_Q.npy"
)

RESULTS = Path(
    "results/dynamic/final_evaluation"
)

FIGURES = Path(
    "figures/dynamic/final_evaluation"
)

RESULTS.mkdir(
    parents=True, exist_ok=True
)

FIGURES.mkdir(
    parents=True, exist_ok=True
)


# ==========================================
# UTILITY FUNCTIONS
# ==========================================

def rmse(errors):

    if len(errors) == 0:
        return np.nan

    return float(
        np.sqrt(
            np.mean(np.square(errors))
        )
    )


def get_pose(env):

    return np.array([
        env.robot.x,
        env.robot.y,
        env.robot.theta
    ], dtype=float)


def get_noise_level(
    scenario,
    step,
    total_steps
):

    segment = min(
        int(
            4 * step / max(1, total_steps)
        ),
        3
    )

    return SCENARIOS[
        scenario
    ][segment]


# ==========================================
# LANDMARK MAPPING EVALUATION
# ==========================================

def evaluate_map(slam, actual):

    estimated = slam.get_landmarks()

    errors = []

    for signature, position in estimated.items():

        if signature in actual:

            errors.append(
                np.linalg.norm(
                    position
                    - actual[signature]
                )
            )

    coverage = (
        100 * len(errors) / len(actual)
    )

    return {

        "mapping_rmse": rmse(errors),

        "landmarks": len(errors),

        "coverage_percent": coverage,

        "complete_map_rmse":
            rmse(errors)
            if len(errors) == len(actual)
            else np.nan
    }


# ==========================================
# MEASUREMENT STATISTICS
# ==========================================

def measurement_statistics(slam):

    if hasattr(slam, "adaptive_noise"):

        noise = slam.adaptive_noise

        accepted = noise.accepted_count

        adapted = noise.adapted_count

        rejected = noise.rejected_count

    else:

        accepted = slam.correction_count

        adapted = 0

        rejected = 0

    total = accepted + adapted + rejected

    return {

        "accepted": accepted,

        "adapted": adapted,

        "rejected": rejected,

        "rejection_rate":
            100 * rejected / total
            if total else np.nan,

        "adaptation_rate":
            100 * adapted / total
            if total else np.nan
    }


# ==========================================
# EXECUTE PAIRED EXPERIMENT
# ==========================================

def run_experiment(
    trajectory,
    scenario,
    seed
):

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

    # ======================================
    # INITIALIZE ALGORITHMS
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

    observations = sensor.apply(
        list(env.sense_round())
    )

    for slam in models.values():

        slam.update(
            deepcopy(observations)
        )

    errors = {

        method: [
            np.linalg.norm(
                initial_pose[:2]
                - slam.get_robot_pose()[:2]
            )
        ]

        for method, slam in models.items()
    }

    odometry_errors = [0.0]

    processing_times = {
        method: []
        for method in METHODS
    }

    history = []

    # ======================================
    # DYNAMIC SIMULATION
    # ======================================

    for step, control in enumerate(
        controls, start=1
    ):

        noise_level = get_noise_level(
            scenario,
            step - 1,
            total_steps
        )

        sensor.set_level(noise_level)

        # Move the actual robot
        env.move(
            Control_xy(*control)
        )

        actual_pose = get_pose(env)

        # Odometry prediction
        odometry = (
            env.motion.A @ odometry
            + env.motion.B @ control
        )

        odometry_error = np.linalg.norm(
            actual_pose[:2]
            - odometry[:2]
        )

        odometry_errors.append(
            odometry_error
        )

        # Identical observations for all methods
        observations = sensor.apply(
            list(env.sense_round())
        )

        for method, slam in models.items():

            measurements = deepcopy(
                observations
            )

            start = perf_counter()

            slam.predict(control)

            slam.update(measurements)

            elapsed = (
                perf_counter() - start
            ) * 1000

            processing_times[
                method
            ].append(elapsed)

            estimated_pose = (
                slam.get_robot_pose()
            )

            error = np.linalg.norm(
                actual_pose[:2]
                - estimated_pose[:2]
            )

            errors[method].append(error)

            mapping = evaluate_map(
                slam,
                actual_landmarks
            )

            history.append({

                "trajectory": trajectory,

                "scenario": scenario,

                "seed": seed,

                "method": method,

                "step": step,

                "progress":
                    step / total_steps,

                "noise_level": noise_level,

                "true_x": actual_pose[0],

                "true_y": actual_pose[1],

                "estimated_x":
                    estimated_pose[0],

                "estimated_y":
                    estimated_pose[1],

                "odometry_error":
                    odometry_error,

                "localization_error":
                    error,

                "mapping_rmse":
                    mapping["mapping_rmse"],

                "landmarks":
                    mapping["landmarks"],

                "coverage_percent":
                    mapping["coverage_percent"],

                "processing_time_ms":
                    elapsed
            })

    # ======================================
    # FINAL PERFORMANCE METRICS
    # ======================================

    records = []

    outliers = sum(
        item["outlier"]
        for item in sensor.history
    )

    injected_rate = (
        100 * outliers / len(sensor.history)
        if sensor.history else 0
    )

    for method, slam in models.items():

        mapping = evaluate_map(
            slam,
            actual_landmarks
        )

        statistics = measurement_statistics(
            slam
        )

        records.append({

            "trajectory": trajectory,

            "scenario": scenario,

            "seed": seed,

            "method": method,

            "movements": total_steps,

            "odometry_rmse":
                rmse(odometry_errors),

            "localization_rmse":
                rmse(errors[method]),

            "final_error":
                errors[method][-1],

            "mapping_rmse":
                mapping["mapping_rmse"],

            "complete_map_rmse":
                mapping["complete_map_rmse"],

            "landmarks":
                mapping["landmarks"],

            "coverage_percent":
                mapping["coverage_percent"],

            "accepted":
                statistics["accepted"],

            "adapted":
                statistics["adapted"],

            "rejected":
                statistics["rejected"],

            "rejection_rate":
                statistics["rejection_rate"],

            "adaptation_rate":
                statistics["adaptation_rate"],

            "injected_outlier_rate":
                injected_rate,

            "processing_time_ms":
                np.mean(
                    processing_times[method]
                )
        })

    return records, history


# ==========================================
# SAVE VISUALIZATION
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
# PERFORMANCE SUMMARY
# ==========================================

def summarize(results, group_columns):

    return results.groupby(
        group_columns
    ).agg(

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

        mapping_std=(
            "mapping_rmse", "std"
        ),

        complete_map_rmse=(
            "complete_map_rmse", "mean"
        ),

        complete_map_runs=(
            "complete_map_rmse", "count"
        ),

        final_error=(
            "final_error", "mean"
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

        adaptation_rate=(
            "adaptation_rate", "mean"
        ),

        injected_outlier_rate=(
            "injected_outlier_rate", "mean"
        ),

        processing_time_ms=(
            "processing_time_ms", "mean"
        ),

        runs=(
            "localization_rmse", "count"
        )

    ).reset_index()


# ==========================================
# PAIRED ALGORITHM COMPARISONS
# ==========================================

def paired_comparison(results):

    keys = [
        "trajectory",
        "scenario",
        "seed"
    ]

    comparisons = []

    for scenario in SCENARIOS:

        selected = results[
            results["scenario"] == scenario
        ]

        for metric in [

            "localization_rmse",

            "complete_map_rmse",

            "coverage_percent"

        ]:

            table = selected.pivot(
                index=keys,
                columns="method",
                values=metric
            )

            for baseline, candidate in [

                (
                    "Standard EKF",
                    "Adaptive EKF"
                ),

                (
                    "Standard EKF",
                    "Robust Adaptive EKF"
                ),

                (
                    "Adaptive EKF",
                    "Robust Adaptive EKF"
                )

            ]:

                paired = table[[
                    baseline,
                    candidate
                ]].dropna()

                if metric == "coverage_percent":

                    wins = (
                        paired[candidate]
                        > paired[baseline]
                    ).sum()

                    improvement = (
                        paired[candidate]
                        - paired[baseline]
                    )

                else:

                    wins = (
                        paired[candidate]
                        < paired[baseline]
                    ).sum()

                    improvement = (
                        paired[baseline]
                        - paired[candidate]
                    )

                ties = np.isclose(
                    paired[baseline],
                    paired[candidate],
                    rtol=0,
                    atol=1e-10
                ).sum()

                comparisons.append({

                    "scenario": scenario,

                    "metric": metric,

                    "baseline": baseline,

                    "candidate": candidate,

                    "paired_runs":
                        len(paired),

                    "wins":
                        int(wins),

                    "ties":
                        int(ties),

                    "mean_improvement":
                        improvement.mean(),

                    "baseline_mean":
                        paired[baseline].mean(),

                    "candidate_mean":
                        paired[candidate].mean()
                })

    return pd.DataFrame(comparisons)


# ==========================================
# GENERATE FINAL GRAPHS
# ==========================================

def generate_figures(
    overall,
    summary,
    history
):

    colors = [
        "firebrick",
        "royalblue",
        "seagreen"
    ]

    scenario_names = {
        "constant_normal": "Normal",
        "constant_high": "High",
        "increasing_noise": "Increasing",
        "decreasing_noise": "Decreasing",
        "sudden_changes": "Sudden changes"
    }

    def plot_metric(
        metric,
        title,
        ylabel,
        filename,
        include_odometry=False
    ):

        table = overall.pivot(
            index="scenario",
            columns="method",
            values=metric
        ).reindex(
            list(SCENARIOS)
        )[METHODS]

        plot_colors = colors.copy()

        if include_odometry:

            odometry = overall.groupby(
                "scenario"
            )["odometry_rmse"].mean()

            table.insert(
                0,
                "Odometry",
                odometry.reindex(table.index)
            )

            plot_colors.insert(
                0, "gray"
            )

        table = table.rename(
            index=scenario_names
        )

        ax = table.plot(
            kind="bar",
            figsize=(12, 6),
            color=plot_colors
        )

        ax.set_title(title)

        ax.set_xlabel(
            "Sensor noise scenario"
        )

        ax.set_ylabel(ylabel)

        ax.grid(
            axis="y",
            alpha=0.25
        )

        plt.xticks(rotation=0)

        save_plot(filename)

    # Graph 1
    plot_metric(
        "localization_rmse",
        "Final Localization Performance",
        "Mean localization RMSE",
        "final_localization",
        include_odometry=True
    )

    # Graph 2
    plot_metric(
        "mapping_rmse",
        "Final Landmark Mapping Performance",
        "Mapping RMSE of discovered landmarks",
        "final_mapping"
    )

    # Graph 3
    plot_metric(
        "complete_map_rmse",
        "Complete Map Accuracy",
        "Complete-map RMSE",
        "final_complete_mapping"
    )

    # Graph 4
    plot_metric(
        "coverage_percent",
        "Final Landmark Coverage",
        "Coverage (%)",
        "final_landmark_coverage"
    )

    # Graph 5
    plot_metric(
        "processing_time_ms",
        "Final Computational Performance",
        "Mean processing time (ms)",
        "final_processing_time"
    )

    # Graph 6
    plot_metric(
        "rejection_rate",
        "Measurement Rejection Performance",
        "Rejected repeat observations (%)",
        "final_rejection_rate"
    )

    # Graph 7
    plot_metric(
        "adaptation_rate",
        "Measurement Adaptation Performance",
        "Adapted repeat observations (%)",
        "final_adaptation_rate"
    )

    # Graph 8
    plot_metric(
        "final_error",
        "Final Robot Position Error",
        "Mean final position error",
        "final_position_error"
    )

    # Graphs 9-12:
    # Localization accuracy by trajectory

    for trajectory in TRAJECTORIES:

        selected = summary[
            summary["trajectory"] == trajectory
        ]

        table = selected.pivot(
            index="scenario",
            columns="method",
            values="localization_rmse"
        ).reindex(
            list(SCENARIOS)
        )[METHODS]

        table = table.rename(
            index=scenario_names
        )

        ax = table.plot(
            kind="bar",
            figsize=(11, 6),
            color=colors
        )

        ax.set_title(
            f"{trajectory.capitalize()} "
            f"Trajectory: Final Evaluation"
        )

        ax.set_ylabel(
            "Mean localization RMSE"
        )

        ax.set_xlabel(
            "Sensor noise scenario"
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

        plt.xticks(rotation=0)

        save_plot(
            f"final_{trajectory}_comparison"
        )

    # Graphs 13-15:
    # Error evolution under changing noise
    # Rectangular trajectory, averaged over seeds

    for scenario in [

        "increasing_noise",

        "decreasing_noise",

        "sudden_changes"

    ]:

        selected = history[
            (history["scenario"] == scenario)
            & (
                history["trajectory"]
                == "rectangle"
            )
        ]

        table = selected.groupby([
            "progress",
            "method"
        ])[
            "localization_error"
        ].mean().unstack()

        ax = table[METHODS].plot(
            figsize=(11, 6),
            color=colors,
            linewidth=2
        )

        for boundary in [

            0.25, 0.50, 0.75

        ]:

            ax.axvline(
                boundary,
                color="gray",
                linestyle="--",
                alpha=0.6
            )

        ax.set_title(
            f"Localization Error Evolution: "
            f"{scenario_names[scenario]}"
        )

        ax.set_xlabel(
            "Normalized simulation progress"
        )

        ax.set_ylabel(
            "Mean localization error"
        )

        ax.grid(alpha=0.25)

        save_plot(
            f"final_{scenario}_evolution"
        )


# ==========================================
# MAIN EXPERIMENT
# ==========================================

def main():

    all_records = []

    all_history = []

    total_runs = (

        len(TRAJECTORIES)

        * len(SCENARIOS)

        * len(SEEDS)

    )

    completed = 0

    print("\nFINAL INDEPENDENT EVALUATION")

    print("\nMeasurement covariance:")

    print(Q)

    print("\nTest seeds:", SEEDS)

    print("Paired scenarios:", total_runs)

    for trajectory in TRAJECTORIES:

        for scenario in SCENARIOS:

            for seed in SEEDS:

                records, history = (
                    run_experiment(
                        trajectory,
                        scenario,
                        seed
                    )
                )

                all_records.extend(records)

                all_history.extend(history)

                completed += 1

                standard = records[0]

                adaptive = records[1]

                robust = records[2]

                print(

                    f"[{completed}/{total_runs}] | "

                    f"{trajectory} | "

                    f"{scenario} | "

                    f"Seed={seed} | "

                    f"Standard="
                    f"{standard['localization_rmse']:.3f} | "

                    f"Adaptive="
                    f"{adaptive['localization_rmse']:.3f} | "

                    f"Robust="
                    f"{robust['localization_rmse']:.3f}"

                )

    # ======================================
    # SAVE RESULTS
    # ======================================

    results = pd.DataFrame(
        all_records
    )

    history = pd.DataFrame(
        all_history
    )

    results.to_csv(
        RESULTS / "final_results.csv",
        index=False
    )

    history.to_csv(
        RESULTS / "final_cycle_history.csv",
        index=False
    )

    summary = summarize(

        results,

        [
            "trajectory",
            "scenario",
            "method"
        ]

    )

    summary.to_csv(
        RESULTS / "final_summary.csv",
        index=False
    )

    overall = summarize(

        results,

        [
            "scenario",
            "method"
        ]

    )

    overall.to_csv(
        RESULTS / "overall_summary.csv",
        index=False
    )

    aggregate = summarize(

        results,

        ["method"]

    )

    aggregate.to_csv(
        RESULTS / "aggregate_summary.csv",
        index=False
    )

    paired = paired_comparison(
        results
    )

    paired.to_csv(
        RESULTS / "paired_comparison.csv",
        index=False
    )

    # ======================================
    # PRINT RESULTS
    # ======================================

    print("\nOVERALL SCENARIO RESULTS")

    columns = [

        "scenario",

        "method",

        "odometry_rmse",

        "localization_rmse",

        "mapping_rmse",

        "complete_map_runs",

        "coverage_percent",

        "processing_time_ms"

    ]

    print(
        overall[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nAGGREGATE PERFORMANCE")

    print(
        aggregate.round(4)
        .to_string(index=False)
    )

    print("\nPAIRED COMPARISONS")

    print(
        paired.round(4)
        .to_string(index=False)
    )

    # ======================================
    # GENERATE FIGURES
    # ======================================

    generate_figures(
        overall,
        summary,
        history
    )

    print("\nResults saved to:", RESULTS)

    print("Figures saved to:", FIGURES)

    print(
        "\nFinal independent evaluation "
        "completed successfully."
    )


if __name__ == "__main__":

    main()
