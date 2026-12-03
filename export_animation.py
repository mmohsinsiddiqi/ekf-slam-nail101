
import argparse
import numpy as np
import matplotlib.pyplot as plt
import imageio_ffmpeg

from pathlib import Path
from matplotlib.animation import (
    FuncAnimation,
    PillowWriter,
    FFMpegWriter
)

from interactive_slam import InteractiveSLAM


# Configure FFmpeg for MP4 export
plt.rcParams["animation.ffmpeg_path"] = (
    imageio_ffmpeg.get_ffmpeg_exe()
)


NOISE_LEVELS = [
    "normal",
    "low",
    "medium",
    "high"
]


def export_animation(
    trajectory="rectangle",
    noise="normal",
    dynamic_noise=False,
    seed=42,
    fps=5,
    output_format="both"
):

    # Initialize existing EKF-SLAM dashboard
    dashboard = InteractiveSLAM()

    dashboard.seed = seed

    dashboard.trajectory_type = trajectory

    dashboard.noise_level = (
        "normal" if dynamic_noise else noise
    )

    # Synchronize dashboard controls
    trajectory_types = [
        "rectangle",
        "circle",
        "zigzag",
        "random"
    ]

    dashboard.trajectory_selector.eventson = False

    dashboard.trajectory_selector.set_active(
        trajectory_types.index(trajectory)
    )

    dashboard.trajectory_selector.eventson = True

    dashboard.noise_selector.eventson = False

    dashboard.noise_selector.set_active(
        NOISE_LEVELS.index(
            dashboard.noise_level
        )
    )

    dashboard.noise_selector.eventson = True

    dashboard.reset(None)

    simulation = dashboard.simulation

    total_steps = len(
        simulation.controls
    )

    # Hide interactive controls for export
    for ax in dashboard.fig.axes:

        if ax not in dashboard.axes.flat:
            ax.set_visible(False)

    # Improve animation layout
    dashboard.fig.subplots_adjust(
        left=0.07,
        right=0.79,
        top=0.87,
        bottom=0.08,
        hspace=0.35,
        wspace=0.30
    )

    dashboard.status_text.set_position(
        (0.82, 0.80)
    )

    dashboard.status_text.set_fontsize(10)

    output = Path(
        "figures/dynamic/animations"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    noise_label = (
        "dynamic" if dynamic_noise else noise
    )

    filename = (
        f"{trajectory}_{noise_label}_seed_{seed}"
    )

    def initialize():

        dashboard.simulation = (
            dashboard.create_simulation()
        )

        if dynamic_noise:

            dashboard.simulation.sensor_noise.set_level(
                "normal"
            )

        dashboard.running = True

        dashboard.draw()

        return []

    def update(frame):

        sim = dashboard.simulation

        # Advance to the requested frame
        while sim.step < frame:

            if dynamic_noise:

                progress = sim.step / total_steps

                index = min(
                    int(progress * 4),
                    3
                )

                selected_noise = (
                    NOISE_LEVELS[index]
                )

                sim.sensor_noise.set_level(
                    selected_noise
                )

            sim.next_cycle()

        dashboard.running = (
            sim.step < total_steps
        )

        # Update robot and complete map
        dashboard.draw()

        # Export progress
        print(
            f"Rendering frame "
            f"{frame}/{total_steps}"
        )

        return []

    animation = FuncAnimation(
        dashboard.fig,
        update,
        init_func=initialize,
        frames=range(total_steps + 1),
        interval=1000 / fps,
        repeat=False,
        blit=False,
        cache_frame_data=False
    )

    print("\nANIMATION CONFIGURATION")

    print("Trajectory:", trajectory)
    print("Noise:", noise_label)
    print("Seed:", seed)
    print("Frames:", total_steps + 1)
    print("FPS:", fps)

    # Export GIF animation
    if output_format in ["gif", "both"]:

        gif_path = output / f"{filename}.gif"

        animation.save(
            gif_path,
            writer=PillowWriter(fps=fps),
            dpi=100
        )

        print("\nGIF saved:", gif_path)

    # Export MP4 animation
    if output_format in ["mp4", "both"]:

        mp4_path = output / f"{filename}.mp4"

        animation.save(
            mp4_path,
            writer=FFMpegWriter(
                fps=fps,
                bitrate=2500,
                codec="libx264",
                extra_args=[
                    "-pix_fmt", "yuv420p"
                ]
            ),
            dpi=120
        )

        print("\nMP4 saved:", mp4_path)

    # Save the final simulation frame
    final_path = (
        output / f"{filename}_final.png"
    )

    dashboard.fig.savefig(
        final_path,
        dpi=200,
        bbox_inches="tight"
    )

    print("Final frame saved:", final_path)

    plt.close(dashboard.fig)

    print(
        "\nAnimation export completed successfully."
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Export EKF-SLAM animations"
    )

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
        "--noise",
        choices=NOISE_LEVELS,
        default="normal"
    )

    parser.add_argument(
        "--dynamic-noise",
        action="store_true"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--fps",
        type=int,
        default=5
    )

    parser.add_argument(
        "--format",
        choices=[
            "gif",
            "mp4",
            "both"
        ],
        default="both"
    )

    args = parser.parse_args()

    export_animation(
        trajectory=args.trajectory,
        noise=args.noise,
        dynamic_noise=args.dynamic_noise,
        seed=args.seed,
        fps=args.fps,
        output_format=args.format
    )
