
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.widgets import Button, RadioButtons, Slider
from matplotlib.patches import Ellipse, Polygon, Circle

from dynamic_simulation import DynamicSimulation


class InteractiveSLAM:

    def __init__(self):

        self.trajectory_type = "rectangle"
        self.noise_level = "normal"
        self.seed = 42
        self.running = False

        # Load calibrated measurement covariance
        self.Q = np.load(
            "results/dynamic/calibration/best_Q.npy"
        )

        self.simulation = self.create_simulation()

        # Create dashboard
        self.fig, self.axes = plt.subplots(
            2, 2, figsize=(16, 10)
        )

        self.ax_true = self.axes[0, 0]
        self.ax_map = self.axes[0, 1]
        self.ax_error = self.axes[1, 0]
        self.ax_noise = self.axes[1, 1]

        self.fig.subplots_adjust(
            left=0.06,
            right=0.78,
            top=0.88,
            bottom=0.15,
            hspace=0.35,
            wspace=0.28
        )

        # Create simulation timer
        self.timer = self.fig.canvas.new_timer(
            interval=300
        )

        self.timer.add_callback(self.tick)

        # Create interactive controls
        self.create_controls()

        self.fig.canvas.mpl_connect(
            "close_event", self.close
        )

        self.draw()

    # ==========================================
    # CREATE SIMULATION
    # ==========================================

    def create_simulation(self):

        simulation = DynamicSimulation(
            trajectory_type=self.trajectory_type,
            seed=self.seed,
            range_variance=float(self.Q[0, 0]),
            bearing_variance=float(self.Q[1, 1])
        )

        simulation.sensor_noise.set_level(
            self.noise_level
        )

        return simulation

    # ==========================================
    # INTERACTIVE CONTROLS
    # ==========================================

    def create_controls(self):

        start_ax = self.fig.add_axes(
            [0.06, 0.04, 0.10, 0.05]
        )

        pause_ax = self.fig.add_axes(
            [0.18, 0.04, 0.10, 0.05]
        )

        reset_ax = self.fig.add_axes(
            [0.30, 0.04, 0.10, 0.05]
        )

        save_ax = self.fig.add_axes(
            [0.42, 0.04, 0.12, 0.05]
        )

        self.start_button = Button(
            start_ax, "Start"
        )

        self.pause_button = Button(
            pause_ax, "Pause"
        )

        self.reset_button = Button(
            reset_ax, "Reset"
        )

        self.save_button = Button(
            save_ax, "Save Results"
        )

        self.start_button.on_clicked(self.start)
        self.pause_button.on_clicked(self.pause)
        self.reset_button.on_clicked(self.reset)
        self.save_button.on_clicked(self.save)

        # ------------------------------------------
        # Trajectory selection
        # ------------------------------------------

        trajectory_ax = self.fig.add_axes(
            [0.81, 0.66, 0.17, 0.19]
        )

        trajectory_ax.set_title(
            "Robot Trajectory",
            fontsize=11,
            fontweight="bold"
        )

        self.trajectory_selector = RadioButtons(
            trajectory_ax,
            (
                "rectangle",
                "circle",
                "zigzag",
                "random"
            ),
            active=0
        )

        self.trajectory_selector.on_clicked(
            self.change_trajectory
        )

        # ------------------------------------------
        # Dynamic sensor noise selection
        # ------------------------------------------

        noise_ax = self.fig.add_axes(
            [0.81, 0.42, 0.17, 0.19]
        )

        noise_ax.set_title(
            "Sensor Noise",
            fontsize=11,
            fontweight="bold"
        )

        self.noise_selector = RadioButtons(
            noise_ax,
            (
                "normal",
                "low",
                "medium",
                "high"
            ),
            active=0
        )

        self.noise_selector.on_clicked(
            self.change_noise
        )

        # ------------------------------------------
        # Animation speed
        # ------------------------------------------

        speed_ax = self.fig.add_axes(
            [0.63, 0.06, 0.29, 0.025]
        )

        self.speed_slider = Slider(
            speed_ax,
            "Speed",
            valmin=0.5,
            valmax=5.0,
            valinit=1.0,
            valstep=0.5
        )

        self.speed_slider.on_changed(
            self.change_speed
        )

        # ------------------------------------------
        # Simulation status panel
        # ------------------------------------------

        self.status_text = self.fig.text(
            0.81, 0.38, "",
            fontsize=9,
            verticalalignment="top",
            linespacing=1.3
        )

    # ==========================================
    # START SIMULATION
    # ==========================================

    def start(self, event):

        if self.simulation.step >= len(
            self.simulation.controls
        ):

            self.reset(None)

        if not self.running:

            self.running = True

            self.timer.start()

        self.draw()

    # ==========================================
    # PAUSE SIMULATION
    # ==========================================

    def pause(self, event):

        self.running = False

        self.timer.stop()

        self.draw()

    # ==========================================
    # RESET SIMULATION
    # ==========================================

    def reset(self, event):

        self.running = False

        self.timer.stop()

        # Preserve trajectory and noise selection
        self.simulation = self.create_simulation()

        print("\nSimulation reset.")

        print(
            "Trajectory:",
            self.trajectory_type
        )

        print(
            "Noise level:",
            self.noise_level
        )

        self.draw()

    # ==========================================
    # CHANGE TRAJECTORY
    # ==========================================

    def change_trajectory(self, label):

        self.trajectory_type = label

        print(
            f"\nTrajectory changed to: {label}"
        )

        self.reset(None)

    # ==========================================
    # CHANGE SENSOR NOISE
    # ==========================================

    def change_noise(self, label):

        # Store selected noise level
        self.noise_level = label

        # Change noise without resetting the map
        self.simulation.sensor_noise.set_level(
            label
        )

        sensor = self.simulation.sensor_noise

        print("\nSENSOR NOISE UPDATED")

        print(
            "Noise level:",
            sensor.level
        )

        print(
            "Range noise SD:",
            sensor.range_std
        )

        print(
            "Bearing noise SD:",
            sensor.bearing_std
        )

        print(
            f"Outlier probability: "
            f"{sensor.outlier_probability:.0%}"
        )

        print(
            "Robot and map remain unchanged."
        )

        print(
            "New noise applies to the next cycle."
        )

        self.draw()

    # ==========================================
    # CHANGE ANIMATION SPEED
    # ==========================================

    def change_speed(self, value):

        self.timer.interval = max(
            30, int(300 / value)
        )

    # ==========================================
    # SIMULATION CYCLE
    # ==========================================

    def tick(self):

        if not self.running:
            return

        moved = self.simulation.next_cycle()

        # Stop after the final movement
        if (
            not moved
            or self.simulation.step >= len(
                self.simulation.controls
            )
        ):

            self.running = False

            self.timer.stop()

            print("\nSimulation completed.")

        # Update all dashboard panels
        self.draw()

    # ==========================================
    # SAVE RESULTS
    # ==========================================

    def save(self, event):

        self.simulation.save_results()

        output = Path(
            "figures/dynamic/dashboard"
        )

        output.mkdir(
            parents=True,
            exist_ok=True
        )

        filename = (
            f"{self.trajectory_type}_"
            f"{self.noise_level}_"
            f"seed_{self.seed}_"
            f"cycle_{self.simulation.step}"
        )

        # Save dashboard as PNG
        self.fig.savefig(
            output / f"{filename}.png",
            dpi=200,
            bbox_inches="tight"
        )

        # Save dashboard as PDF
        self.fig.savefig(
            output / f"{filename}.pdf",
            bbox_inches="tight"
        )

        print("\nDashboard results saved.")

        print(
            "PNG:",
            output / f"{filename}.png"
        )

        print(
            "PDF:",
            output / f"{filename}.pdf"
        )

    # ==========================================
    # CLOSE SIMULATION
    # ==========================================

    def close(self, event):

        self.timer.stop()

        self.running = False

    # ==========================================
    # DRAW ROBOT
    # ==========================================

    def draw_robot(self, ax, pose, color):

        x, y, theta = pose

        # Robot shape in local coordinates
        body = np.array([
            [12, 0],
            [-8, 8],
            [-5, 0],
            [-8, -8]
        ])

        rotation = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)]
        ])

        body = body @ rotation.T

        body += np.array([x, y])

        robot = Polygon(
            body,
            closed=True,
            facecolor=color,
            edgecolor="black",
            linewidth=0.8,
            zorder=10
        )

        ax.add_patch(robot)

    # ==========================================
    # DRAW UNCERTAINTY ELLIPSE
    # ==========================================

    def draw_ellipse(
        self,
        ax,
        position,
        covariance
    ):

        covariance = (
            covariance + covariance.T
        ) / 2

        if not np.all(
            np.isfinite(covariance)
        ):

            return

        values, vectors = np.linalg.eigh(
            covariance
        )

        order = np.argsort(values)[::-1]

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

        # 95 percent confidence ellipse
        width, height = (
            2 * np.sqrt(5.991 * values)
        )

        ellipse = Ellipse(
            position,
            width=width,
            height=height,
            angle=angle,
            edgecolor="royalblue",
            facecolor="royalblue",
            alpha=0.15
        )

        ax.add_patch(ellipse)

    # ==========================================
    # MAP CONFIGURATION
    # ==========================================

    def configure_map(self, ax, title):

        ax.set_xlim(-50, 655)
        ax.set_ylim(-50, 500)

        ax.set_aspect("equal")

        ax.set_title(
            title,
            fontweight="bold"
        )

        ax.set_xlabel("X position")
        ax.set_ylabel("Y position")

        ax.grid(alpha=0.2)

    # ==========================================
    # PANEL 1: ACTUAL ENVIRONMENT
    # ==========================================

    def draw_environment(self):

        ax = self.ax_true

        true_path = np.asarray(
            self.simulation.true_history
        )

        pose = true_path[-1]

        # Draw actual landmarks
        for feature in self.simulation.env.map:

            center = feature.shape.centroid

            circle = Circle(
                (center.x, center.y),
                radius=5,
                color="darkorange"
            )

            ax.add_patch(circle)

            ax.annotate(
                f"L{feature.signature}",
                (center.x, center.y),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8
            )

        # Actual robot trajectory
        ax.plot(
            true_path[:, 0],
            true_path[:, 1],
            color="green",
            linewidth=2,
            label="Actual trajectory"
        )

        # Use the noise level of the last
        # completed measurement cycle.
        # This avoids recoloring old observations
        # when the user selects a new condition.
        current_level = (
            self.simulation.records[-1].get(
                "noise_level", "normal"
            )
        )

        noise_colors = {
            "normal": "seagreen",
            "low": "goldenrod",
            "medium": "darkorange",
            "high": "firebrick"
        }

        ray_color = noise_colors[
            current_level
        ]

        # Draw current sensor measurements
        for r, phi, signature in (
            self.simulation.measurements
        ):

            if signature is None:
                continue

            if not np.all(
                np.isfinite([r, phi])
            ) or r <= 0:

                continue

            angle = pose[2] + phi

            endpoint = pose[:2] + r * np.array([
                np.cos(angle),
                np.sin(angle)
            ])

            ax.plot(
                [pose[0], endpoint[0]],
                [pose[1], endpoint[1]],
                linestyle="--",
                color=ray_color,
                alpha=0.5
            )

            ax.scatter(
                *endpoint,
                color=ray_color,
                s=12
            )

        self.draw_robot(
            ax, pose, "green"
        )

        self.configure_map(
            ax,
            f"Actual Environment "
            f"| Noise: {current_level.capitalize()}"
        )

        ax.legend(
            loc="upper center",
            fontsize=8
        )

    # ==========================================
    # PANEL 2: DYNAMIC ESTIMATED MAP
    # ==========================================

    def draw_estimated_map(self):

        ax = self.ax_map

        slam = self.simulation.slam

        ekf_path = np.asarray(
            self.simulation.ekf_history
        )

        odometry = np.asarray(
            self.simulation.odometry_history
        )

        # Odometry trajectory
        ax.plot(
            odometry[:, 0],
            odometry[:, 1],
            "--",
            color="gray",
            label="Odometry"
        )

        # Estimated EKF-SLAM trajectory
        ax.plot(
            ekf_path[:, 0],
            ekf_path[:, 1],
            color="royalblue",
            linewidth=2,
            label="Adaptive EKF-SLAM"
        )

        # Draw estimated landmarks
        for signature, position in (
            slam.get_landmarks().items()
        ):

            ax.scatter(
                *position,
                marker="x",
                color="blue",
                s=60
            )

            ax.annotate(
                f"L{signature}",
                position,
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8
            )

            j = slam.landmark_slots[
                signature
            ]

            idx = 3 + 3 * j

            covariance = slam.sigma[
                idx:idx + 2,
                idx:idx + 2
            ]

            self.draw_ellipse(
                ax,
                position,
                covariance
            )

        # Robot position uncertainty
        self.draw_ellipse(
            ax,
            ekf_path[-1, :2],
            slam.sigma[:2, :2]
        )

        # Estimated robot
        self.draw_robot(
            ax,
            ekf_path[-1],
            "royalblue"
        )

        self.configure_map(
            ax,
            "Dynamically Estimated Map"
        )

        ax.legend(
            loc="upper center",
            fontsize=8
        )

    # ==========================================
    # PANEL 3: LOCALIZATION ERROR
    # ==========================================

    def draw_errors(self):

        ax = self.ax_error

        records = self.simulation.records

        steps = [
            r["step"] for r in records
        ]

        odometry_errors = [
            r["odometry_error"]
            for r in records
        ]

        ekf_errors = [
            r["ekf_error"]
            for r in records
        ]

        ax.plot(
            steps,
            odometry_errors,
            "--",
            color="gray",
            label="Odometry"
        )

        ax.plot(
            steps,
            ekf_errors,
            color="royalblue",
            linewidth=2,
            label="Adaptive EKF-SLAM"
        )

        # Highlight changes in sensor noise
        noise_colors = {
            "normal": "seagreen",
            "low": "goldenrod",
            "medium": "darkorange",
            "high": "firebrick"
        }

        for i in range(1, len(records)):

            current = records[i].get(
                "noise_level", "normal"
            )

            previous = records[i - 1].get(
                "noise_level", "normal"
            )

            if current != previous:

                ax.axvline(
                    records[i]["step"],
                    color=noise_colors[current],
                    linestyle=":",
                    linewidth=1.5,
                    alpha=0.8
                )

                ax.text(
                    records[i]["step"],
                    0.98,
                    current.capitalize(),
                    transform=ax.get_xaxis_transform(),
                    rotation=90,
                    verticalalignment="top",
                    fontsize=8,
                    color=noise_colors[current]
                )

        ax.set_xlim(
            0,
            len(self.simulation.controls)
        )

        ax.set_ylim(
            0,
            max(
                5,
                max(odometry_errors) * 1.2,
                max(ekf_errors) * 1.2
            )
        )

        ax.set_title(
            "Live Localization Error",
            fontweight="bold"
        )

        ax.set_xlabel("Simulation cycle")
        ax.set_ylabel("Position error")

        ax.legend(fontsize=8)

        ax.grid(alpha=0.3)

    # ==========================================
    # PANEL 4: ADAPTIVE MEASUREMENTS
    # ==========================================

    def draw_noise(self):

        ax = self.ax_noise

        noise = (
            self.simulation.slam.adaptive_noise
        )

        labels = [
            "Accepted",
            "Adapted",
            "Rejected"
        ]

        values = [
            noise.accepted_count,
            noise.adapted_count,
            noise.rejected_count
        ]

        total = sum(values)

        bars = ax.bar(
            labels,
            values,
            color=[
                "seagreen",
                "orange",
                "firebrick"
            ]
        )

        bar_labels = [
            f"{value}\n"
            f"({100 * value / total:.1f}%)"
            if total > 0 else "0"
            for value in values
        ]

        ax.bar_label(
            bars,
            labels=bar_labels,
            padding=4,
            fontsize=9
        )

        ax.set_ylim(
            0,
            max(10, max(values) * 1.35)
        )

        ax.set_title(
            "Adaptive Measurement Decisions",
            fontweight="bold"
        )

        ax.set_ylabel(
            "Cumulative observations"
        )

        ax.grid(
            axis="y",
            alpha=0.3
        )

    # ==========================================
    # UPDATE COMPLETE DASHBOARD
    # ==========================================

    def draw(self):

        # Clear and redraw every panel
        for ax in self.axes.flat:

            ax.clear()

        self.draw_environment()
        self.draw_estimated_map()
        self.draw_errors()
        self.draw_noise()

        sim = self.simulation

        sensor = sim.sensor_noise

        last = sim.records[-1]

        if sim.step >= len(sim.controls):

            status = "Completed"

        elif self.running:

            status = "Running"

        else:

            status = "Paused"

        # Calculate running RMSE
        ekf_errors = [
            r["ekf_error"]
            for r in sim.records
        ]

        odometry_errors = [
            r["odometry_error"]
            for r in sim.records
        ]

        ekf_rmse = np.sqrt(
            np.mean(np.square(ekf_errors))
        )

        odometry_rmse = np.sqrt(
            np.mean(np.square(odometry_errors))
        )

        # Current-cycle measurement statistics
        stats = sim.slam.cycle_history[-1]

        # Cumulative measurement statistics
        adaptive = sim.slam.adaptive_noise

        total = (
            adaptive.accepted_count
            + adaptive.adapted_count
            + adaptive.rejected_count
        )

        rejection_rate = (
            100 * adaptive.rejected_count / total
            if total > 0 else 0
        )

        # Update simulation status
        self.status_text.set_text(
            f"Status: {status}\n"
            f"Cycle: {sim.step}/"
            f"{len(sim.controls)}\n"
            f"Landmarks: "
            f"{sim.slam.initialized_count}/"
            f"{sim.slam.n_landmarks}\n"
            f"Current error: "
            f"{last['ekf_error']:.3f}\n"
            f"EKF RMSE: {ekf_rmse:.3f}\n"
            f"Odometry RMSE: {odometry_rmse:.3f}\n\n"

            f"SELECTED SENSOR NOISE\n"
            f"Level: {sensor.level.capitalize()}\n"
            f"Range SD: {sensor.range_std:.1f}\n"
            f"Bearing SD: "
            f"{sensor.bearing_std:.2f} rad\n"
            f"Outlier probability: "
            f"{sensor.outlier_probability:.0%}\n\n"

            f"LAST CYCLE\n"
            f"Accepted: {stats['accepted']}\n"
            f"Adapted: {stats['adapted']}\n"
            f"Rejected: {stats['rejected']}\n"
            f"Total rejection: "
            f"{rejection_rate:.1f}%\n\n"

            f"BASE COVARIANCE\n"
            f"Range: {self.Q[0, 0]:.0f}\n"
            f"Bearing: {self.Q[1, 1]:.3f}"
        )

        # Update main title
        self.fig.suptitle(
            "Adaptive Extended Kalman Filter SLAM\n"
            f"{self.trajectory_type.capitalize()} "
            f"Trajectory | "
            f"Cycle {sim.step}/{len(sim.controls)} | "
            f"Selected Noise: "
            f"{sensor.level.capitalize()}",
            fontsize=15,
            fontweight="bold"
        )

        # Refresh the dashboard
        self.fig.canvas.draw_idle()


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    dashboard = InteractiveSLAM()

    plt.show()
