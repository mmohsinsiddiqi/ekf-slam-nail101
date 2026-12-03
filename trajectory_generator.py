
import numpy as np


def generate_trajectory(
    trajectory_type="rectangle",
    initial_position=(150, 150),
    step_size=35,
    n_steps=40,
    seed=42
):

    start = np.asarray(
        initial_position, dtype=float
    )

    rng = np.random.default_rng(seed)

    if trajectory_type == "rectangle":

        controls = (
            [[step_size, 0]] * 9
            + [[0, step_size]] * 5
            + [[-step_size, 0]] * 9
            + [[0, -step_size]] * 5
        )

        return np.asarray(controls, dtype=float)

    elif trajectory_type == "circle":

        radius = 120

        angles = np.linspace(
            np.pi,
            np.pi + 2 * np.pi,
            n_steps + 1
        )

        center = start + np.array([
            radius, 0
        ])

        points = np.column_stack([
            center[0] + radius * np.cos(angles),
            center[1] + radius * np.sin(angles)
        ])

        return np.diff(points, axis=0)

    elif trajectory_type == "zigzag":

        points = [start.copy()]

        for i in range(1, 11):

            x = start[0] + i * step_size

            y = (
                start[1] + 100
                if i % 2 == 1
                else start[1]
            )

            points.append([x, y])

        return np.diff(
            np.asarray(points),
            axis=0
        )

    elif trajectory_type == "random":

        position = start.copy()

        lower = np.array([50, 50])
        upper = np.array([550, 400])

        controls = []

        for _ in range(n_steps):

            angle = rng.uniform(
                -np.pi, np.pi
            )

            movement = step_size * np.array([
                np.cos(angle),
                np.sin(angle)
            ])

            next_position = np.clip(
                position + movement,
                lower,
                upper
            )

            controls.append(
                next_position - position
            )

            position = next_position

        return np.asarray(controls)

    else:

        raise ValueError(
            f"Unknown trajectory: {trajectory_type}"
        )


def get_trajectory_points(
    initial_position,
    controls
):

    initial_position = np.asarray(
        initial_position, dtype=float
    )

    positions = [initial_position.copy()]

    current = initial_position.copy()

    for control in controls:

        current = current + control

        positions.append(current.copy())

    return np.asarray(positions)
