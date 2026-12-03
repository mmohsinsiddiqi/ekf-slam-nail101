
import argparse
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation
from matplotlib.patches import Ellipse

from dynamic_simulation import DynamicSimulation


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
    "--interval",
    type=int,
    default=300
)

parser.add_argument(
    "--seed",
    type=int,
    default=42
)

args = parser.parse_args()

simulation = DynamicSimulation(
    trajectory_type=args.trajectory,
    seed=args.seed
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 7)
)

ax_map, ax_error = axes

true_landmarks = {}

for feature in simulation.env.map:

    center = feature.shape.centroid

    true_landmarks[float(feature.signature)] = (
        center.x,
        center.y
    )


def draw_ellipse(ax, center, covariance):

    values, vectors = np.linalg.eigh(
        covariance
    )

    order = values.argsort()[::-1]

    values = np.maximum(
        values[order], 0
    )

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
        center,
        width=width,
        height=height,
        angle=angle,
        edgecolor="blue",
        facecolor="none",
        alpha=0.6
    )

    ax.add_patch(ellipse)


def draw_frame():

    ax_map.clear()
    ax_error.clear()

    true_path = np.asarray(
        simulation.true_history
    )

    odometry_path = np.asarray(
        simulation.odometry_history
    )

    ekf_path = np.asarray(
        simulation.ekf_history
    )

    # Plot robot trajectories
    ax_map.plot(
        true_path[:, 0],
        true_path[:, 1],
        color="green",
        linewidth=2,
        label="Ground truth"
    )

    ax_map.plot(
        odometry_path[:, 0],
        odometry_path[:, 1],
        "--",
        color="gray",
        label="Odometry"
    )

    ax_map.plot(
        ekf_path[:, 0],
        ekf_path[:, 1],
        color="blue",
        linewidth=2,
        label="Adaptive EKF-SLAM"
    )

    # Current robot positions
    ax_map.scatter(
        *true_path[-1, :2],
        marker=">",
        color="green",
        s=150
    )

    ax_map.scatter(
        *ekf_path[-1, :2],
        marker="o",
        color="blue",
        s=70
    )

    # True landmarks
    actual = np.asarray(
        list(true_landmarks.values())
    )

    ax_map.scatter(
        actual[:, 0],
        actual[:, 1],
        marker="*",
        color="orange",
        s=150,
        label="True landmarks"
    )

    # Estimated landmarks
    for signature, position in (
        simulation.slam.get_landmarks().items()
    ):

        ax_map.scatter(
            position[0],
            position[1],
            marker="x",
            color="blue",
            s=80
        )

        ax_map.annotate(
            f"L{signature}",
            position,
            xytext=(5, 5),
            textcoords="offset points"
        )

        j = simulation.slam.landmark_slots[
            signature
        ]

        idx = 3 + 3 * j

        covariance = (
            simulation.slam.sigma[
                idx:idx + 2,
                idx:idx + 2
            ]
        )

        draw_ellipse(
            ax_map,
            position,
            covariance
        )

    # Robot uncertainty
    draw_ellipse(
        ax_map,
        ekf_path[-1, :2],
        simulation.slam.sigma[:2, :2]
    )

    # Live sensor rays
    robot = true_path[-1]

    for r, phi, signature in (
        simulation.measurements
    ):

        if signature is None:
            continue

        if not np.all(
            np.isfinite([r, phi])
        ) or r <= 0:
            continue

        angle = robot[2] + phi

        endpoint = robot[:2] + r * np.array([
            np.cos(angle),
            np.sin(angle)
        ])

        ax_map.plot(
            [robot[0], endpoint[0]],
            [robot[1], endpoint[1]],
            "--",
            color="orange",
            alpha=0.35
        )

    # Map configuration
    ax_map.set_xlim(-30, 640)
    ax_map.set_ylim(-30, 480)

    ax_map.set_aspect("equal")

    ax_map.set_xlabel("X position")
    ax_map.set_ylabel("Y position")

    ax_map.set_title(
        "Live EKF-SLAM Map"
    )

    ax_map.grid(alpha=0.2)
    ax_map.legend(loc="upper center")

    # Live localization error
    steps = [
        row["step"]
        for row in simulation.records
    ]

    odometry_errors = [
        row["odometry_error"]
        for row in simulation.records
    ]

    ekf_errors = [
        row["ekf_error"]
        for row in simulation.records
    ]

    ax_error.plot(
        steps,
        odometry_errors,
        "--",
        color="gray",
        label="Odometry error"
    )

    ax_error.plot(
        steps,
        ekf_errors,
        color="blue",
        label="Adaptive EKF error"
    )

    ax_error.set_xlim(
        0, len(simulation.controls)
    )

    ax_error.set_xlabel("Simulation cycle")
    ax_error.set_ylabel("Localization error")

    ax_error.set_title(
        "Live Localization Performance"
    )

    ax_error.grid(alpha=0.3)
    ax_error.legend()

    stats = simulation.slam.cycle_history[-1]

    fig.suptitle(
        f"Adaptive EKF-SLAM | "
        f"{args.trajectory.capitalize()}\n"
        f"Cycle: {simulation.step}/"
        f"{len(simulation.controls)} | "
        f"Landmarks: {simulation.slam.initialized_count}/6\n"
        f"Accepted: {stats['accepted']} | "
        f"Adapted: {stats['adapted']} | "
        f"Rejected: {stats['rejected']}",
        fontsize=12
    )


def animate(frame):

    # Advance exactly one simulation cycle
    # for each new frame.
    if frame > simulation.step:

        simulation.next_cycle()

    # Update the complete map
    draw_frame()


animation = FuncAnimation(
    fig,
    animate,
    frames=range(
        len(simulation.controls) + 1
    ),
    interval=args.interval,
    repeat=False,
    blit=False,
    cache_frame_data=False
)

fig.tight_layout(
    rect=[0, 0, 1, 0.87]
)

plt.show()

simulation.save_results()
