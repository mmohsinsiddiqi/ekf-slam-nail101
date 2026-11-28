
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.patches import Ellipse

Path("figures").mkdir(exist_ok=True)

df = pd.read_csv("results/simulation_results.csv")
landmarks = pd.read_csv("results/landmark_results.csv")
covariance = np.load("results/covariance_matrix.npy")


def save_plot(name):

    plt.tight_layout()

    plt.savefig(
        f"figures/{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.savefig(
        f"figures/{name}.pdf",
        bbox_inches="tight"
    )

    plt.close()

    print(f"Generated: {name}")


# 1. Robot trajectory comparison

plt.figure(figsize=(10, 7))

plt.plot(
    df["true_x"], df["true_y"],
    label="Ground truth", linewidth=2
)

plt.plot(
    df["odometry_x"], df["odometry_y"],
    "--", label="Odometry"
)

plt.plot(
    df["ekf_x"], df["ekf_y"],
    "-.", label="EKF-SLAM"
)

plt.scatter(
    landmarks["true_x"],
    landmarks["true_y"],
    marker="*",
    s=120,
    label="True landmarks"
)

plt.xlabel("X position")
plt.ylabel("Y position")
plt.title("Robot Trajectory Comparison")
plt.axis("equal")
plt.legend()
plt.grid(alpha=0.3)

save_plot("robot_trajectory")


# 2. Localization error

plt.figure(figsize=(10, 5))

plt.plot(
    df["step"],
    df["odometry_error"],
    label="Odometry",
    marker="o"
)

plt.plot(
    df["step"],
    df["ekf_error"],
    label="EKF-SLAM",
    marker="s"
)

plt.xlabel("Time step")
plt.ylabel("Position error")
plt.title("Localization Error Over Time")
plt.legend()
plt.grid(alpha=0.3)

save_plot("localization_error")


# 3. Landmark mapping and uncertainty

fig, ax = plt.subplots(figsize=(10, 7))

ax.scatter(
    landmarks["true_x"],
    landmarks["true_y"],
    marker="*",
    s=150,
    label="True landmarks"
)

ax.scatter(
    landmarks["estimated_x"],
    landmarks["estimated_y"],
    marker="x",
    s=100,
    label="Estimated landmarks"
)

for _, row in landmarks.iterrows():

    ax.plot(
        [row["true_x"], row["estimated_x"]],
        [row["true_y"], row["estimated_y"]],
        "--",
        alpha=0.5
    )

    P = np.array([
        [row["cov_xx"], row["cov_xy"]],
        [row["cov_xy"], row["cov_yy"]]
    ])

    values, vectors = np.linalg.eigh(P)

    order = values.argsort()[::-1]

    values = np.maximum(values[order], 0)
    vectors = vectors[:, order]

    angle = np.degrees(
        np.arctan2(vectors[1, 0], vectors[0, 0])
    )

    # Approximate 95% confidence ellipse
    width, height = 2 * np.sqrt(5.991 * values)

    ellipse = Ellipse(
        (row["estimated_x"], row["estimated_y"]),
        width=width,
        height=height,
        angle=angle,
        fill=False,
        linewidth=1.5
    )

    ax.add_patch(ellipse)

    ax.annotate(
        f"L{row['signature']}",
        (row["estimated_x"], row["estimated_y"])
    )

ax.set_xlabel("X position")
ax.set_ylabel("Y position")
ax.set_title("Landmark Mapping and Uncertainty")
ax.set_aspect("equal")
ax.legend()
ax.grid(alpha=0.3)

save_plot("landmark_mapping")


# 4. Covariance matrix heatmap

plt.figure(figsize=(9, 8))

plt.imshow(covariance, cmap="coolwarm")
plt.colorbar(label="Covariance")

plt.xlabel("State index")
plt.ylabel("State index")
plt.title("Final EKF-SLAM Covariance Matrix")

save_plot("covariance_heatmap")


# 5. Localization RMSE comparison

odometry_rmse = np.sqrt(
    np.mean(df["odometry_error"] ** 2)
)

ekf_rmse = np.sqrt(
    np.mean(df["ekf_error"] ** 2)
)

plt.figure(figsize=(7, 5))

bars = plt.bar(
    ["Odometry", "EKF-SLAM"],
    [odometry_rmse, ekf_rmse]
)

plt.bar_label(bars, fmt="%.4f")

plt.ylabel("Position RMSE")
plt.title("Localization RMSE Comparison")
plt.grid(axis="y", alpha=0.3)

save_plot("rmse_comparison")


# 6. Robot position uncertainty

plt.figure(figsize=(10, 5))

plt.plot(
    df["step"],
    df["position_uncertainty"],
    marker="o"
)

plt.xlabel("Time step")
plt.ylabel("Position covariance trace")
plt.title("Robot Position Uncertainty Over Time")
plt.grid(alpha=0.3)

save_plot("uncertainty_over_time")


# 7. Landmark discovery

plt.figure(figsize=(10, 5))

plt.step(
    df["step"],
    df["landmarks"],
    where="post"
)

plt.xlabel("Time step")
plt.ylabel("Number of discovered landmarks")
plt.title("Landmark Discovery Over Time")
plt.ylim(0, 7)
plt.grid(alpha=0.3)

save_plot("landmark_discovery")


# 8. Individual landmark mapping errors

plt.figure(figsize=(9, 5))

bars = plt.bar(
    landmarks["signature"].astype(str),
    landmarks["mapping_error"]
)

plt.bar_label(bars, fmt="%.2f")

plt.xlabel("Landmark signature")
plt.ylabel("Mapping error")
plt.title("Individual Landmark Estimation Errors")
plt.grid(axis="y", alpha=0.3)

save_plot("landmark_errors")


# 9. Computational time

plt.figure(figsize=(10, 5))

plt.plot(
    df["step"].iloc[1:],
    df["time_ms"].iloc[1:],
    marker="o"
)

plt.axhline(
    df["time_ms"].iloc[1:].mean(),
    linestyle="--",
    label="Average processing time"
)

plt.xlabel("Time step")
plt.ylabel("Processing time (ms)")
plt.title("EKF-SLAM Computational Time")
plt.legend()
plt.grid(alpha=0.3)

save_plot("computational_time")


# 10. Measurement corrections

plt.figure(figsize=(10, 5))

plt.plot(
    df["step"],
    df["corrections"],
    marker="o"
)

plt.xlabel("Time step")
plt.ylabel("Cumulative corrections")
plt.title("EKF Measurement Corrections")
plt.grid(alpha=0.3)

save_plot("measurement_corrections")

print("\nAll simulation graphs generated successfully.")
