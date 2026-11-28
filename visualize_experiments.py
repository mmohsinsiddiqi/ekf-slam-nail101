
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

Path("figures/experiments").mkdir(
    parents=True, exist_ok=True
)

calibration = pd.read_csv(
    "results/experiments/calibration.csv"
)

results = pd.read_csv(
    "results/experiments/test_results.csv"
)

summary = pd.read_csv(
    "results/experiments/summary.csv"
)


def save_plot(name):

    plt.tight_layout()

    for extension in ["png", "pdf"]:

        plt.savefig(
            f"figures/experiments/{name}.{extension}",
            dpi=300,
            bbox_inches="tight"
        )

    plt.close()

    print("Generated:", name)


# 1. Measurement covariance calibration

table = calibration.pivot(
    index="range_variance",
    columns="bearing_variance",
    values="mean_rmse"
)

plt.figure(figsize=(8, 6))

plt.imshow(
    table.values,
    aspect="auto",
    cmap="viridis"
)

plt.colorbar(label="Mean localization RMSE")

plt.xticks(
    range(len(table.columns)),
    table.columns
)

plt.yticks(
    range(len(table.index)),
    table.index
)

for i in range(len(table.index)):
    for j in range(len(table.columns)):

        plt.text(
            j, i,
            f"{table.values[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.xlabel("Bearing variance")
plt.ylabel("Range variance")
plt.title("Measurement Noise Calibration")

save_plot("noise_calibration_heatmap")


# 2. Localization accuracy comparison

plt.figure(figsize=(10, 6))

plt.bar(
    summary["method"],
    summary["mean_rmse"],
    yerr=summary["std_rmse"],
    capsize=6
)

plt.ylabel("Mean localization RMSE")
plt.title("Localization Accuracy Across Test Seeds")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)

save_plot("final_rmse_comparison")


# 3. RMSE distribution

methods = [
    "Odometry",
    "Original EKF-SLAM",
    "Extended EKF-SLAM",
    "Calibrated EKF-SLAM"
]

values = [
    results.loc[
        results["method"] == method,
        "localization_rmse"
    ].values
    for method in methods
]

plt.figure(figsize=(10, 6))

plt.boxplot(
    values,
    tick_labels=methods
)

plt.ylabel("Localization RMSE")
plt.title("Localization Error Distribution")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)

save_plot("rmse_distribution")


# 4. Mapping accuracy

mapping = summary.dropna(
    subset=["mean_mapping_rmse"]
)

plt.figure(figsize=(9, 5))

bars = plt.bar(
    mapping["method"],
    mapping["mean_mapping_rmse"]
)

plt.bar_label(bars, fmt="%.3f")
plt.ylabel("Landmark mapping RMSE")
plt.title("Mapping Accuracy Comparison")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)

save_plot("mapping_accuracy")


# 5. Computational time

timing = summary.dropna(
    subset=["mean_time_ms"]
)

plt.figure(figsize=(9, 5))

bars = plt.bar(
    timing["method"],
    timing["mean_time_ms"]
)

plt.bar_label(bars, fmt="%.4f")
plt.ylabel("Processing time per step (ms)")
plt.title("Computational Time Comparison")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)

save_plot("processing_time_comparison")


# 6. Performance across individual seeds

plt.figure(figsize=(11, 6))

for method in methods:

    subset = results[
        results["method"] == method
    ].sort_values("seed")

    plt.plot(
        subset["seed"],
        subset["localization_rmse"],
        marker="o",
        label=method
    )

plt.xlabel("Random seed")
plt.ylabel("Localization RMSE")
plt.title("Performance Across Held-out Seeds")
plt.legend()
plt.grid(alpha=0.3)

save_plot("multi_seed_comparison")


# 7. Final position error

plt.figure(figsize=(10, 5))

bars = plt.bar(
    summary["method"],
    summary["mean_final_error"]
)

plt.bar_label(bars, fmt="%.3f")
plt.ylabel("Mean final position error")
plt.title("Final Position Accuracy")
plt.xticks(rotation=15)
plt.grid(axis="y", alpha=0.3)

save_plot("final_position_error")


# 8. Calibration performance

plt.figure(figsize=(10, 6))

for bearing_var in sorted(
    calibration["bearing_variance"].unique()
):

    subset = calibration[
        calibration["bearing_variance"]
        == bearing_var
    ].sort_values("range_variance")

    plt.plot(
        subset["range_variance"],
        subset["mean_rmse"],
        marker="o",
        label=f"Bearing variance={bearing_var}"
    )

plt.xscale("log")
plt.xlabel("Range measurement variance")
plt.ylabel("Mean localization RMSE")
plt.title("Effect of Measurement Noise Settings")
plt.legend()
plt.grid(alpha=0.3)

save_plot("measurement_noise_sensitivity")

print("\nAll experimental graphs generated.")
