
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO

from dynamic_simulation import DynamicSimulation


RESULTS = Path("results/dynamic/calibration")
FIGURES = Path("figures/dynamic/calibration")

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


CONFIGURATIONS = [
    (64, 0.001),
    (400, 0.01),
    (1600, 0.01),
    (4096, 0.01),
    (4096, 0.05),
    (6400, 0.05)
]

CALIBRATION_SEEDS = [1, 2, 3, 4, 5]

TEST_SEEDS = [101, 102, 103, 104, 105]

TRAJECTORIES = [
    "rectangle",
    "circle",
    "zigzag",
    "random"
]


def evaluate(
    trajectory,
    seed,
    range_var,
    bearing_var
):

    simulation = DynamicSimulation(
        trajectory_type=trajectory,
        seed=seed,
        range_variance=range_var,
        bearing_variance=bearing_var
    )

    # Suppress individual cycle messages
    with redirect_stdout(StringIO()):

        while simulation.next_cycle():
            pass

    df = pd.DataFrame(simulation.records)

    # Localization accuracy
    odometry_rmse = np.sqrt(
        np.mean(df["odometry_error"] ** 2)
    )

    ekf_rmse = np.sqrt(
        np.mean(df["ekf_error"] ** 2)
    )

    # Actual landmark positions
    true_landmarks = {}

    for feature in simulation.env.map:

        center = feature.shape.centroid

        true_landmarks[
            float(feature.signature)
        ] = np.array([
            center.x,
            center.y
        ])

    # Estimated landmark positions
    estimated = simulation.slam.get_landmarks()

    mapping_errors = []

    for signature, position in estimated.items():

        actual = true_landmarks[signature]

        error = np.linalg.norm(
            actual - position
        )

        mapping_errors.append(error)

    mapping_rmse = (
        np.sqrt(
            np.mean(np.square(mapping_errors))
        )
        if mapping_errors
        else np.nan
    )

    noise = simulation.slam.adaptive_noise

    accepted = noise.accepted_count
    adapted = noise.adapted_count
    rejected = noise.rejected_count

    total = accepted + adapted + rejected

    rejection_rate = (
        100 * rejected / total
        if total > 0 else np.nan
    )

    return {
        "trajectory": trajectory,
        "seed": seed,
        "range_variance": range_var,
        "bearing_variance": bearing_var,
        "odometry_rmse": odometry_rmse,
        "ekf_rmse": ekf_rmse,
        "mapping_rmse": mapping_rmse,
        "final_error": df["ekf_error"].iloc[-1],
        "accepted": accepted,
        "adapted": adapted,
        "rejected": rejected,
        "rejection_rate": rejection_rate,
        "landmarks": len(estimated),
        "time_ms": df["time_ms"].iloc[1:].mean()
    }


# ----------------------------------------
# PHASE 1: CALIBRATION
# ----------------------------------------

records = []

print("Starting adaptive noise calibration")

for range_var, bearing_var in CONFIGURATIONS:

    for seed in CALIBRATION_SEEDS:

        result = evaluate(
            "rectangle",
            seed,
            range_var,
            bearing_var
        )

        records.append(result)

        print(
            f"Seed={seed} | "
            f"Range={range_var} | "
            f"Bearing={bearing_var} | "
            f"EKF RMSE={result['ekf_rmse']:.3f} | "
            f"Mapping RMSE={result['mapping_rmse']:.3f} | "
            f"Rejected={result['rejection_rate']:.2f}%"
        )


calibration = pd.DataFrame(records)

calibration.to_csv(
    RESULTS / "calibration_results.csv",
    index=False
)

summary = calibration.groupby([
    "range_variance",
    "bearing_variance"
]).agg(
    mean_ekf_rmse=("ekf_rmse", "mean"),
    mean_mapping_rmse=("mapping_rmse", "mean"),
    mean_final_error=("final_error", "mean"),
    mean_rejection_rate=("rejection_rate", "mean"),
    mean_landmarks=("landmarks", "mean")
).reset_index()

# Prefer configurations that map all six
# landmarks on every calibration run.
eligible = summary[
    (summary["mean_landmarks"] == 6)
    & summary["mean_mapping_rmse"].notna()
].copy()

if eligible.empty:
    raise RuntimeError(
        "No configuration mapped all landmarks."
    )

# Equal weighting of localization and mapping
# errors, normalized to baseline values.
baseline = summary.iloc[0]

summary["score"] = (
    summary["mean_ekf_rmse"]
    / max(baseline["mean_ekf_rmse"], 1e-12)
    +
    summary["mean_mapping_rmse"]
    / max(baseline["mean_mapping_rmse"], 1e-12)
)

eligible = summary[
    (summary["mean_landmarks"] == 6)
    & summary["score"].notna()
].sort_values("score")

summary.to_csv(
    RESULTS / "calibration_summary.csv",
    index=False
)

best = eligible.iloc[0]

best_range = float(best["range_variance"])
best_bearing = float(best["bearing_variance"])

np.save(
    RESULTS / "best_Q.npy",
    np.diag([
        best_range,
        best_bearing,
        0.001
    ])
)

print("\nCALIBRATION SUMMARY")
print(summary.round(4).to_string(index=False))

print("\nSELECTED CONFIGURATION")
print("Range variance:", best_range)
print("Bearing variance:", best_bearing)


# ----------------------------------------
# PHASE 2: HELD-OUT EVALUATION
# ----------------------------------------

test_records = []

for trajectory in TRAJECTORIES:

    for seed in TEST_SEEDS:

        for method, r, b in [
            ("Baseline adaptive EKF", 64, 0.001),
            ("Calibrated adaptive EKF",
             best_range, best_bearing)
        ]:

            result = evaluate(
                trajectory,
                seed,
                r,
                b
            )

            result["method"] = method

            test_records.append(result)

            print(
                f"{trajectory} | "
                f"Seed={seed} | "
                f"{method} | "
                f"RMSE={result['ekf_rmse']:.3f}"
            )


test_df = pd.DataFrame(test_records)

test_df.to_csv(
    RESULTS / "held_out_results.csv",
    index=False
)

test_summary = test_df.groupby([
    "trajectory",
    "method"
]).agg(
    odometry_rmse=("odometry_rmse", "mean"),
    ekf_rmse=("ekf_rmse", "mean"),
    mapping_rmse=("mapping_rmse", "mean"),
    rejection_rate=("rejection_rate", "mean"),
    final_error=("final_error", "mean"),
    landmarks=("landmarks", "mean")
).reset_index()

test_summary.to_csv(
    RESULTS / "held_out_summary.csv",
    index=False
)

print("\nHELD-OUT EXPERIMENTAL RESULTS")

print(
    test_summary.round(4).to_string(index=False)
)


# ----------------------------------------
# PHASE 3: VISUALIZATION
# ----------------------------------------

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


# Configuration labels
labels = [
    f"{r:g}, {b:g}"
    for r, b in zip(
        summary["range_variance"],
        summary["bearing_variance"]
    )
]


# Graph 1: Localization accuracy
plt.figure(figsize=(10, 5))

plt.bar(
    labels,
    summary["mean_ekf_rmse"]
)

plt.xlabel("Range and bearing variance")
plt.ylabel("Mean localization RMSE")
plt.title("Adaptive Noise Calibration")
plt.grid(axis="y", alpha=0.3)

save_plot("adaptive_calibration_rmse")


# Graph 2: Mapping accuracy
plt.figure(figsize=(10, 5))

plt.bar(
    labels,
    summary["mean_mapping_rmse"]
)

plt.xlabel("Range and bearing variance")
plt.ylabel("Mean landmark mapping RMSE")
plt.title("Landmark Mapping Accuracy")
plt.grid(axis="y", alpha=0.3)

save_plot("adaptive_mapping_accuracy")


# Graph 3: Measurement rejection
plt.figure(figsize=(10, 5))

plt.bar(
    labels,
    summary["mean_rejection_rate"]
)

plt.xlabel("Range and bearing variance")
plt.ylabel("Rejected observations (%)")
plt.title("Measurement Rejection Rate")
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)

save_plot("adaptive_rejection_rate")


# Graph 4: Different trajectories
table = test_summary.pivot(
    index="trajectory",
    columns="method",
    values="ekf_rmse"
)

ax = table.plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_ylabel("Mean localization RMSE")
ax.set_xlabel("Trajectory")
ax.set_title("Held-out Trajectory Comparison")
ax.grid(axis="y", alpha=0.3)

plt.xticks(rotation=0)

save_plot("adaptive_trajectory_comparison")


print("\nAdaptive calibration completed successfully.")
