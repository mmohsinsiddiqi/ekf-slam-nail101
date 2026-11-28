
import numpy as np
import pandas as pd

from pathlib import Path
from time import perf_counter

from nail101.environment import demo_book_dots
from nail101.interface import Control_xy
from nail101.ekf_slam import Ekf_slam

from ekf_slam_project import EKFSLAM


Path("results/experiments").mkdir(
    parents=True, exist_ok=True
)

CALIBRATION_SEEDS = [1, 2, 3, 4, 5]

TEST_SEEDS = [
    101, 102, 103, 104, 105,
    106, 107, 108, 109, 110
]

BASELINE_Q = np.diag([
    64.0, 0.001, 0.001
])

CONTROLS = (
    [[35, 0]] * 9
    + [[0, 35]] * 5
    + [[-35, 0]] * 9
    + [[0, -35]] * 5
)


def generate_simulation(seed):
    """
    Generate a fixed simulation for fair comparison.
    """

    np.random.seed(seed)

    env = demo_book_dots()

    initial_pose = np.array([
        env.robot.x,
        env.robot.y,
        env.robot.theta
    ], dtype=float)

    true_landmarks = {}

    for feature in env.map:

        center = feature.shape.centroid

        true_landmarks[float(feature.signature)] = (
            np.array([center.x, center.y])
        )

    observations = [
        env.sense_round()
    ]

    true_poses = [
        initial_pose.copy()
    ]

    odometry_poses = [
        initial_pose.copy()
    ]

    odometry = initial_pose.copy()

    for control in CONTROLS:

        u = np.asarray(control, dtype=float)

        env.move(Control_xy(*u))

        true_poses.append(
            np.array([
                env.robot.x,
                env.robot.y,
                env.robot.theta
            ])
        )

        odometry = (
            env.motion.A @ odometry
            + env.motion.B @ u
        )

        odometry_poses.append(
            odometry.copy()
        )

        observations.append(
            env.sense_round()
        )

    return {
        "env": env,
        "initial_pose": initial_pose,
        "true_poses": np.asarray(true_poses),
        "odometry_poses": np.asarray(odometry_poses),
        "observations": observations,
        "true_landmarks": true_landmarks
    }


def calculate_rmse(actual, estimated):

    errors = np.linalg.norm(
        actual - estimated,
        axis=1
    )

    return np.sqrt(
        np.mean(errors**2)
    )


def clean_measurements(measurements):

    valid = []

    for r, phi, signature in measurements:

        if signature is None:
            continue

        if not np.all(
            np.isfinite([r, phi, signature])
        ):
            continue

        if r <= 0:
            continue

        valid.append(
            np.array([r, phi, signature])
        )

    return valid


def evaluate_filter(data, Q, method):

    env = data["env"]

    initial_pose = data["initial_pose"]

    poses = [initial_pose.copy()]

    times = []

    if method == "Original EKF-SLAM":

        slam = Ekf_slam(
            N_OBS=len(env.map),
            env=env,
            Q=Q
        )

        slam.mean[:3] = initial_pose

        slam.measurement(
            clean_measurements(
                data["observations"][0]
            )
        )

        poses[0] = slam.mean[:3].copy()

    else:

        slam = EKFSLAM(
            initial_pose=initial_pose,
            n_landmarks=len(env.map),
            motion=env.motion,
            Q=Q
        )

        slam.update(
            clean_measurements(
                data["observations"][0]
            )
        )

        poses[0] = slam.mean[:3].copy()

    for step, control in enumerate(
        CONTROLS, start=1
    ):

        u = np.asarray(control, dtype=float)

        measurements = clean_measurements(
            data["observations"][step]
        )

        start = perf_counter()

        if method == "Original EKF-SLAM":

            slam.motion(u)
            slam.measurement(measurements)

        else:

            slam.predict(u)
            slam.update(measurements)

        times.append(
            (perf_counter() - start) * 1000
        )

        poses.append(
            slam.mean[:3].copy()
        )

    poses = np.asarray(poses)

    localization_rmse = calculate_rmse(
        data["true_poses"][:, :2],
        poses[:, :2]
    )

    if method == "Original EKF-SLAM":

        estimated_landmarks = {}

        for j, feature in enumerate(env.map):

            if slam.observed[j]:

                idx = 3 + 3 * j

                estimated_landmarks[
                    float(feature.signature)
                ] = slam.mean[idx:idx + 2].copy()

    else:

        estimated_landmarks = (
            slam.get_landmarks()
        )

    mapping_errors = []

    for signature, estimate in (
        estimated_landmarks.items()
    ):

        actual = data["true_landmarks"][
            signature
        ]

        mapping_errors.append(
            np.linalg.norm(actual - estimate)
        )

    mapping_rmse = (
        np.sqrt(
            np.mean(np.square(mapping_errors))
        )
        if mapping_errors
        else np.nan
    )

    final_error = np.linalg.norm(
        data["true_poses"][-1, :2]
        - poses[-1, :2]
    )

    symmetric_cov = (
        slam.sigma + slam.sigma.T
    ) / 2

    minimum_eigenvalue = np.min(
        np.linalg.eigvalsh(symmetric_cov)
    )

    return {
        "method": method,
        "localization_rmse": localization_rmse,
        "mapping_rmse": mapping_rmse,
        "final_error": final_error,
        "landmarks": len(estimated_landmarks),
        "time_ms": np.mean(times),
        "minimum_eigenvalue": minimum_eigenvalue
    }


# -----------------------------------------
# PHASE 1: MEASUREMENT NOISE CALIBRATION
# -----------------------------------------

print("\nGenerating calibration simulations")

calibration_data = {
    seed: generate_simulation(seed)
    for seed in CALIBRATION_SEEDS
}

range_variances = [
    64, 400, 1600, 6400
]

bearing_variances = [
    0.001, 0.01, 0.05
]

calibration_records = []

for range_var in range_variances:

    for bearing_var in bearing_variances:

        Q = np.diag([
            range_var,
            bearing_var,
            0.001
        ])

        errors = []
        mapping_errors = []

        for seed, data in (
            calibration_data.items()
        ):

            result = evaluate_filter(
                data,
                Q,
                "Extended EKF-SLAM"
            )

            errors.append(
                result["localization_rmse"]
            )

            mapping_errors.append(
                result["mapping_rmse"]
            )

        record = {
            "range_variance": range_var,
            "bearing_variance": bearing_var,
            "mean_rmse": np.mean(errors),
            "std_rmse": np.std(errors, ddof=1),
            "mean_mapping_rmse": np.mean(
                mapping_errors
            )
        }

        calibration_records.append(record)

        print(
            f"Range variance={range_var}, "
            f"Bearing variance={bearing_var}, "
            f"Mean RMSE={record['mean_rmse']:.4f}"
        )

calibration_df = pd.DataFrame(
    calibration_records
)

calibration_df = calibration_df.sort_values(
    "mean_rmse"
)

calibration_df.to_csv(
    "results/experiments/calibration.csv",
    index=False
)

best = calibration_df.iloc[0]

best_Q = np.diag([
    best["range_variance"],
    best["bearing_variance"],
    0.001
])

np.save(
    "results/experiments/best_Q.npy",
    best_Q
)

print("\nSELECTED MEASUREMENT COVARIANCE")
print(best_Q)


# -----------------------------------------
# PHASE 2: HELD-OUT TESTING
# -----------------------------------------

print("\nStarting held-out evaluation")

test_records = []

for seed in TEST_SEEDS:

    data = generate_simulation(seed)

    actual = data["true_poses"][:, :2]

    odometry = data["odometry_poses"][:, :2]

    odometry_rmse = calculate_rmse(
        actual, odometry
    )

    test_records.append({
        "seed": seed,
        "method": "Odometry",
        "localization_rmse": odometry_rmse,
        "mapping_rmse": np.nan,
        "final_error": np.linalg.norm(
            actual[-1] - odometry[-1]
        ),
        "landmarks": np.nan,
        "time_ms": np.nan,
        "minimum_eigenvalue": np.nan
    })

    configurations = [
        ("Original EKF-SLAM", BASELINE_Q),
        ("Extended EKF-SLAM", BASELINE_Q),
        ("Calibrated EKF-SLAM", best_Q)
    ]

    for method, Q in configurations:

        result = evaluate_filter(
            data, Q, method
        )

        result["seed"] = seed

        test_records.append(result)

        print(
            f"Seed {seed} | {method} | "
            f"RMSE={result['localization_rmse']:.4f}"
        )

test_df = pd.DataFrame(test_records)

test_df.to_csv(
    "results/experiments/test_results.csv",
    index=False
)

summary = test_df.groupby("method").agg(
    mean_rmse=("localization_rmse", "mean"),
    std_rmse=("localization_rmse", "std"),
    mean_mapping_rmse=("mapping_rmse", "mean"),
    mean_final_error=("final_error", "mean"),
    mean_landmarks=("landmarks", "mean"),
    mean_time_ms=("time_ms", "mean"),
    min_cov_eigenvalue=(
        "minimum_eigenvalue", "min"
    )
).reset_index()

summary.to_csv(
    "results/experiments/summary.csv",
    index=False
)

print("\nFINAL EXPERIMENTAL COMPARISON")

print(
    summary.round(4).to_string(index=False)
)

print("\nAll experiments completed successfully.")
