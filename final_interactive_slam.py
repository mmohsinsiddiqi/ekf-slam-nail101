
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import chi2

from matplotlib.widgets import (
    Slider,
    Button,
    CheckButtons
)

from nail101.environment import demo_book_dots

from trajectory_generator import generate_trajectory

from advanced_interactive_slam import (
    AdvancedInteractiveSLAM
)


# ==========================================
# FINAL INTERACTIVE EKF-SLAM SIMULATOR
# ==========================================

class FinalInteractiveSLAM(
    AdvancedInteractiveSLAM
):

    PROBABILITY_NAMES = [
        "z_hit",
        "z_short",
        "z_max",
        "z_rand"
    ]

    def __init__(self):

        # Read original NAIL101 defaults
        environment = demo_book_dots()

        sensor = environment.sensor

        self.default_probabilities = np.array([
            getattr(sensor, name)
            for name in self.PROBABILITY_NAMES
        ], dtype=float)

        self.default_probabilities /= (
            self.default_probabilities.sum()
        )

        self.probabilities = (
            self.default_probabilities.copy()
        )

        self.default_sensor_parameters = {

            "sigma_hit":
                float(sensor.sigma_hit),

            "lambda_short":
                float(sensor.lambda_short),

            "max_range":
                float(sensor.max_range)
        }

        self.sensor_parameters = (
            self.default_sensor_parameters.copy()
        )

        self.acceptance_confidence = 0.95

        self.rejection_confidence = 0.999

        self.max_scale = 10.0

        self.live_trajectory_switch = True

        self.parameter_updating = False

        self.parameter_fig = None

        # Initialize existing dashboard
        super().__init__()

        self.default_Q = self.Q.copy()

        # Create separate parameter window
        self.create_parameter_window()

        self.apply_all_parameters()

        print(
            "\nFinal interactive EKF-SLAM "
            "simulator initialized."
        )

        self.print_parameters()

    # ======================================
    # APPLY ORIGINAL SENSOR PARAMETERS
    # ======================================

    def apply_sensor_parameters(self):

        sensor = self.env.sensor

        probabilities = np.asarray(
            self.probabilities,
            dtype=float
        )

        probabilities = (
            probabilities / probabilities.sum()
        )

        for name, value in zip(
            self.PROBABILITY_NAMES,
            probabilities
        ):

            setattr(
                sensor,
                name,
                float(value)
            )

        for name, value in (
            self.sensor_parameters.items()
        ):

            setattr(
                sensor,
                name,
                float(value)
            )

    # ======================================
    # APPLY EKF PARAMETERS
    # ======================================

    def apply_ekf_parameters(self):

        if not hasattr(self, "slam"):

            return

        # Fixed covariance used by standard EKF
        # and initialization of new landmarks
        self.slam.Q = self.Q.copy()

        # Adaptive measurement covariance
        if hasattr(
            self.slam,
            "adaptive_noise"
        ):

            noise = self.slam.adaptive_noise

            noise.base_Q = self.Q.copy()

            noise.threshold = chi2.ppf(
                self.acceptance_confidence,
                df=2
            )

            noise.rejection_threshold = (
                chi2.ppf(
                    self.rejection_confidence,
                    df=2
                )
            )

            noise.max_scale = (
                self.max_scale
            )

    # ======================================
    # APPLY ALL LIVE PARAMETERS
    # ======================================

    def apply_all_parameters(self):

        self.apply_sensor_parameters()

        self.apply_ekf_parameters()

        self.update_parameter_status()

    # ======================================
    # INITIALIZE OR RESET SIMULATION
    # ======================================

    def initialize_simulation(self):

        super().initialize_simulation()

        self.apply_sensor_parameters()

        self.apply_ekf_parameters()

    # ======================================
    # GENERATE SENSOR OBSERVATIONS
    # ======================================

    def generate_measurements(self):

        # Apply settings before every scan.
        # This includes the initial scan.
        self.apply_sensor_parameters()

        # Preserve the additional synthetic
        # noise controls from the parent class.
        return super().generate_measurements()

    # ======================================
    # CREATE PARAMETER WINDOW
    # ======================================

    def create_parameter_window(self):

        self.parameter_fig = plt.figure(
            figsize=(10, 10)
        )

        self.parameter_fig.canvas.manager.set_window_title(
            "EKF-SLAM Parameter Controls"
        )

        fig = self.parameter_fig

        fig.suptitle(
            "ADVANCED SENSOR AND EKF PARAMETERS",
            fontsize=15,
            fontweight="bold"
        )

        def make_slider(
            label,
            y,
            minimum,
            maximum,
            initial,
            step=None
        ):

            ax = fig.add_axes([
                0.27, y, 0.59, 0.023
            ])

            return Slider(
                ax,
                label,
                minimum,
                maximum,
                valinit=initial,
                valstep=step
            )

        # ==================================
        # ORIGINAL SENSOR MIXTURE
        # ==================================

        fig.text(
            0.08, 0.925,
            "Original NAIL101 Sensor Probabilities",
            fontsize=12,
            fontweight="bold"
        )

        self.probability_sliders = []

        labels = [
            "z_hit (%)",
            "z_short (%)",
            "z_max (%)",
            "z_rand (%)"
        ]

        positions = [
            0.880,
            0.835,
            0.790,
            0.745
        ]

        for i, label in enumerate(labels):

            slider = make_slider(
                label,
                positions[i],
                0,
                100,
                self.probabilities[i] * 100
            )

            slider.on_changed(
                lambda value, index=i:
                    self.change_probability(
                        index, value
                    )
            )

            self.probability_sliders.append(
                slider
            )

        self.probability_status = fig.text(
            0.27, 0.710,
            "",
            fontsize=10,
            color="green"
        )

        # ==================================
        # ORIGINAL SENSOR SETTINGS
        # ==================================

        fig.text(
            0.08, 0.675,
            "Original Sensor Parameters",
            fontsize=12,
            fontweight="bold"
        )

        self.sigma_slider = make_slider(
            "sigma_hit",
            0.630,
            0.1,
            max(
                200,
                self.sensor_parameters["sigma_hit"]
            ),
            self.sensor_parameters["sigma_hit"]
        )

        self.lambda_slider = make_slider(
            "lambda_short",
            0.585,
            0.001,
            max(
                1.0,
                self.sensor_parameters["lambda_short"]
            ),
            self.sensor_parameters["lambda_short"]
        )

        self.max_range_slider = make_slider(
            "Max. range",
            0.540,
            10,
            max(
                1000,
                self.sensor_parameters["max_range"]
            ),
            self.sensor_parameters["max_range"]
        )

        for slider in [

            self.sigma_slider,

            self.lambda_slider,

            self.max_range_slider

        ]:

            slider.on_changed(
                self.change_original_sensor
            )

        # ==================================
        # EKF MEASUREMENT COVARIANCE
        # ==================================

        fig.text(
            0.08, 0.495,
            "EKF Measurement Covariance",
            fontsize=12,
            fontweight="bold"
        )

        self.q_range_slider = make_slider(
            "Range variance",
            0.450,
            1,
            10000,
            float(self.Q[0, 0])
        )

        self.q_bearing_slider = make_slider(
            "Bearing variance",
            0.405,
            0.0001,
            0.2,
            float(self.Q[1, 1])
        )

        self.q_signature_slider = make_slider(
            "Signature variance",
            0.360,
            0.0001,
            0.1,
            float(self.Q[2, 2])
        )

        # ==================================
        # ADAPTIVE EKF SETTINGS
        # ==================================

        fig.text(
            0.08, 0.315,
            "Adaptive EKF Parameters",
            fontsize=12,
            fontweight="bold"
        )

        self.acceptance_slider = make_slider(
            "Acceptance (%)",
            0.270,
            80,
            99,
            95,
            0.1
        )

        self.rejection_slider = make_slider(
            "Rejection (%)",
            0.225,
            99.1,
            99.99,
            99.9
        )

        self.scale_slider = make_slider(
            "Max. Q scale",
            0.180,
            1,
            50,
            10,
            1
        )

        for slider in [

            self.q_range_slider,

            self.q_bearing_slider,

            self.q_signature_slider,

            self.acceptance_slider,

            self.rejection_slider,

            self.scale_slider

        ]:

            slider.on_changed(
                self.change_ekf_parameters
            )

        # ==================================
        # LIVE TRAJECTORY SWITCHING
        # ==================================

        ax_switch = fig.add_axes([
            0.08, 0.105, 0.82, 0.045
        ])

        self.switch_check = CheckButtons(
            ax_switch,
            [
                "Live trajectory switching "
                "(preserve existing map)"
            ],
            [True]
        )

        self.switch_check.on_clicked(
            self.change_switch_mode
        )

        # ==================================
        # RESET AND DISPLAY BUTTONS
        # ==================================

        ax_reset = fig.add_axes([
            0.18, 0.030, 0.29, 0.045
        ])

        self.reset_parameters_button = Button(
            ax_reset,
            "Restore Defaults"
        )

        self.reset_parameters_button.on_clicked(
            self.restore_defaults
        )

        ax_print = fig.add_axes([
            0.53, 0.030, 0.29, 0.045
        ])

        self.print_parameters_button = Button(
            ax_print,
            "Print Parameters"
        )

        self.print_parameters_button.on_clicked(
            self.print_parameters
        )

        self.update_parameter_status()

    # ======================================
    # NORMALIZE MIXTURE PROBABILITIES
    # ======================================

    def change_probability(
        self,
        index,
        value
    ):

        if self.parameter_updating:

            return

        self.parameter_updating = True

        try:

            selected = np.clip(
                value / 100,
                0,
                1
            )

            old = self.probabilities.copy()

            mask = np.arange(4) != index

            remaining = 1 - selected

            old_remaining = old[mask].sum()

            if old_remaining > 1e-12:

                old[mask] *= (
                    remaining / old_remaining
                )

            else:

                old[mask] = remaining / 3

            old[index] = selected

            self.probabilities = (
                old / old.sum()
            )

            for i, slider in enumerate(
                self.probability_sliders
            ):

                slider.set_val(
                    self.probabilities[i] * 100
                )

        finally:

            self.parameter_updating = False

        self.apply_sensor_parameters()

        self.update_parameter_status()

    # ======================================
    # CHANGE ORIGINAL SENSOR SETTINGS
    # ======================================

    def change_original_sensor(
        self,
        value
    ):

        if self.parameter_updating:

            return

        self.sensor_parameters = {

            "sigma_hit":
                float(self.sigma_slider.val),

            "lambda_short":
                float(self.lambda_slider.val),

            "max_range":
                float(self.max_range_slider.val)
        }

        self.apply_sensor_parameters()

        self.update_parameter_status()

    # ======================================
    # CHANGE EKF PARAMETERS
    # ======================================

    def change_ekf_parameters(
        self,
        value
    ):

        if self.parameter_updating:

            return

        self.Q = np.diag([

            float(self.q_range_slider.val),

            float(self.q_bearing_slider.val),

            float(self.q_signature_slider.val)

        ])

        self.acceptance_confidence = (
            float(self.acceptance_slider.val)
            / 100
        )

        self.rejection_confidence = (
            float(self.rejection_slider.val)
            / 100
        )

        self.max_scale = float(
            self.scale_slider.val
        )

        self.apply_ekf_parameters()

        self.update_parameter_status()

    # ======================================
    # CHANGE TRAJECTORY SWITCHING MODE
    # ======================================

    def change_switch_mode(self, label):

        self.live_trajectory_switch = bool(
            self.switch_check.get_status()[0]
        )

        print(
            "Live trajectory switching:",
            self.live_trajectory_switch
        )

    # ======================================
    # LIVE TRAJECTORY SWITCHING
    # ======================================

    def change_trajectory(self, value):

        if not self.live_trajectory_switch:

            super().change_trajectory(value)

            return

        self.trajectory_type = value

        pose = self.get_true_pose()

        # Generate new motion commands
        # starting at current robot position.
        new_controls = generate_trajectory(
            trajectory_type=value.lower(),
            initial_position=pose[:2],
            seed=self.seed + self.step
        )

        # Keep nominal commands inside
        # the environment boundaries.
        bounds = np.asarray(
            self.env.bounds,
            dtype=float
        ).reshape(-1)

        margin = 10.0

        lower = bounds[:2] + margin

        upper = bounds[2:] - margin

        planned_position = pose[:2].copy()

        bounded_controls = []

        for control in new_controls:

            control = np.asarray(
                control,
                dtype=float
            )

            target = np.clip(
                planned_position + control,
                lower,
                upper
            )

            bounded_control = (
                target - planned_position
            )

            if np.linalg.norm(
                bounded_control
            ) > 1e-8:

                bounded_controls.append(
                    bounded_control
                )

            planned_position = target

        # Preserve all completed movements.
        completed_controls = list(
            self.controls[:self.step]
        )

        self.controls = (

            completed_controls

            + bounded_controls

        )

        # Preserve:
        # self.env
        # self.slam
        # self.slam.mean
        # self.slam.sigma
        # self.slam.landmark_slots
        # self.odometry
        # self.records
        # self.map_history

        print(
            "\nTrajectory changed to:",
            value
        )

        print(
            "Existing confirmed landmarks:",
            self.slam.initialized_count
        )

        print(
            "Current robot pose:",
            pose
        )

        print(
            "Existing map preserved."
        )

        self.draw()

    # ======================================
    # RECORD LIVE PARAMETERS
    # ======================================

    def record(self, processing_time):

        super().record(processing_time)

        latest = self.records[-1]

        for name, probability in zip(

            self.PROBABILITY_NAMES,

            self.probabilities

        ):

            latest[name] = float(
                probability
            )

        latest.update(
            self.sensor_parameters
        )

        latest.update({

            "q_range_variance":
                float(self.Q[0, 0]),

            "q_bearing_variance":
                float(self.Q[1, 1]),

            "q_signature_variance":
                float(self.Q[2, 2]),

            "acceptance_confidence":
                self.acceptance_confidence,

            "rejection_confidence":
                self.rejection_confidence,

            "maximum_q_scale":
                self.max_scale,

            "live_trajectory_switch":
                self.live_trajectory_switch
        })

    # ======================================
    # UPDATE PARAMETER WINDOW STATUS
    # ======================================

    def update_parameter_status(self):

        if not hasattr(
            self,
            "probability_status"
        ):

            return

        total = (
            self.probabilities.sum() * 100
        )

        self.probability_status.set_text(
            f"Total probability: "
            f"{total:.4f}%"
        )

        self.parameter_fig.canvas.draw_idle()

    # ======================================
    # RESTORE DEFAULT SETTINGS
    # ======================================

    def restore_defaults(self, event):

        self.parameter_updating = True

        try:

            self.probabilities = (
                self.default_probabilities.copy()
            )

            self.sensor_parameters = (
                self.default_sensor_parameters.copy()
            )

            self.Q = self.default_Q.copy()

            self.acceptance_confidence = 0.95

            self.rejection_confidence = 0.999

            self.max_scale = 10.0

            for i, slider in enumerate(
                self.probability_sliders
            ):

                slider.set_val(
                    self.probabilities[i] * 100
                )

            self.sigma_slider.set_val(
                self.sensor_parameters[
                    "sigma_hit"
                ]
            )

            self.lambda_slider.set_val(
                self.sensor_parameters[
                    "lambda_short"
                ]
            )

            self.max_range_slider.set_val(
                self.sensor_parameters[
                    "max_range"
                ]
            )

            self.q_range_slider.set_val(
                self.Q[0, 0]
            )

            self.q_bearing_slider.set_val(
                self.Q[1, 1]
            )

            self.q_signature_slider.set_val(
                self.Q[2, 2]
            )

            self.acceptance_slider.set_val(
                95
            )

            self.rejection_slider.set_val(
                99.9
            )

            self.scale_slider.set_val(
                10
            )

            if not self.switch_check.get_status()[0]:

                self.switch_check.set_active(0)

        finally:

            self.parameter_updating = False

        self.apply_all_parameters()

        print(
            "\nDefault sensor and EKF "
            "parameters restored."
        )

    # ======================================
    # PRINT CURRENT PARAMETERS
    # ======================================

    def print_parameters(self, event=None):

        print(
            "\nORIGINAL SENSOR PARAMETERS"
        )

        for name in self.PROBABILITY_NAMES:

            print(
                f"{name}: "
                f"{getattr(self.env.sensor, name):.4f}"
            )

        print(
            "Probability sum:",
            sum(
                getattr(self.env.sensor, name)
                for name in self.PROBABILITY_NAMES
            )
        )

        for name in self.sensor_parameters:

            print(
                f"{name}:",
                getattr(self.env.sensor, name)
            )

        print("\nEKF COVARIANCE")

        print(self.slam.Q)

        print(
            "Acceptance confidence:",
            self.acceptance_confidence
        )

        print(
            "Rejection confidence:",
            self.rejection_confidence
        )

        print(
            "Maximum covariance scale:",
            self.max_scale
        )

        if hasattr(
            self.slam,
            "adaptive_noise"
        ):

            print(
                "Adaptive base covariance:"
            )

            print(
                self.slam.adaptive_noise.base_Q
            )

            print(
                "Acceptance threshold:",
                self.slam.adaptive_noise.threshold
            )

            print(
                "Rejection threshold:",
                self.slam.adaptive_noise.rejection_threshold
            )

        print(
            "Live trajectory switching:",
            self.live_trajectory_switch
        )

    # ======================================
    # CLOSE BOTH WINDOWS
    # ======================================

    def close(self, event):

        super().close(event)

        if self.parameter_fig is not None:

            plt.close(
                self.parameter_fig
            )


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    simulator = FinalInteractiveSLAM()

    simulator.show()
