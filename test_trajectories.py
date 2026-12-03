
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from trajectory_generator import (
    generate_trajectory,
    get_trajectory_points
)

output_dir = Path("figures/dynamic")
output_dir.mkdir(parents=True, exist_ok=True)

initial_position = [150, 150]

trajectory_types = [
    "rectangle",
    "circle",
    "zigzag",
    "random"
]

for trajectory_type in trajectory_types:

    controls = generate_trajectory(
        trajectory_type=trajectory_type,
        initial_position=initial_position
    )

    positions = get_trajectory_points(
        initial_position,
        controls
    )

    distance = np.sum(
        np.linalg.norm(controls, axis=1)
    )

    print("\nTrajectory:", trajectory_type)
    print("Number of movements:", len(controls))
    print("Initial position:", positions[0])
    print("Final position:", positions[-1])
    print("Total distance:", round(distance, 2))

    # Verify trajectory stays within map bounds
    assert np.all(positions[:, 0] >= 5)
    assert np.all(positions[:, 0] <= 605)

    assert np.all(positions[:, 1] >= 0)
    assert np.all(positions[:, 1] <= 450)

    assert np.all(np.isfinite(positions))

    plt.figure(figsize=(9, 6))

    plt.plot(
        positions[:, 0],
        positions[:, 1],
        marker="o",
        markersize=3,
        label="Robot trajectory"
    )

    plt.scatter(
        *positions[0],
        marker="s",
        s=100,
        label="Start"
    )

    plt.scatter(
        *positions[-1],
        marker="X",
        s=100,
        label="End"
    )

    plt.xlim(0, 620)
    plt.ylim(-20, 470)

    plt.xlabel("X position")
    plt.ylabel("Y position")

    plt.title(
        f"{trajectory_type.capitalize()} Trajectory"
    )

    plt.gca().set_aspect("equal")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / f"{trajectory_type}.png",
        dpi=300
    )

    plt.savefig(
        output_dir / f"{trajectory_type}.pdf"
    )

    plt.close()

    print("Trajectory verification: PASSED")

print("\nAll trajectory tests passed successfully.")
