# EKF-SLAM in NAIL101 Environment

## Project Overview

This project implements Extended Kalman Filter Simultaneous Localization and Mapping (EKF-SLAM) in the NAIL101 robotics simulation environment.

The objective is to enable a mobile robot to simultaneously estimate its position and construct a map of an unknown environment using noisy motion and sensor measurements.

The project includes algorithm implementation, mathematical modeling, unit testing, experimental evaluation, and visualization of robot localization and landmark mapping.

## Project Objectives

- Implement EKF-SLAM for robot localization and mapping.
- Predict robot position and orientation.
- Initialize and estimate landmark positions.
- Implement motion and measurement models.
- Calculate measurement Jacobians and Kalman gain.
- Maintain joint state covariance and landmark correlations.
- Compare EKF-SLAM with conventional odometry.
- Evaluate localization accuracy, mapping accuracy, and computational efficiency.
- Investigate the effect of measurement noise on algorithm performance.

## Methodology

The EKF-SLAM algorithm consists of the following stages:

1. State and covariance initialization.
2. Robot motion prediction.
3. Sensor measurement processing.
4. Landmark correspondence.
5. Landmark initialization.
6. Measurement prediction and Jacobian calculation.
7. Kalman gain calculation.
8. State and covariance correction.
9. Map construction and visualization.

The implementation uses the Joseph-form covariance update to improve numerical stability and maintain covariance symmetry.

## Simulation Environment

| Parameter | Value |
|---|---|
| Environment | NAIL101 v1.2.1 |
| Initial robot position | (150, 150) |
| Initial orientation | 0 radians |
| Number of landmarks | 6 |
| Sensor measurements per scan | 200 |
| Maximum sensor range | 500 |
| Robot movements | 28 |
| State vector dimension | 21 |
| Covariance matrix dimension | 21 × 21 |
| Landmark correspondence | Known signatures |

## Project Structure

```text
nail101-1.2.1/
├── src/
├── tests/
├── results/
├── figures/
├── check_environment.py
├── motion_model.py
├── landmark_model.py
├── measurement_model.py
├── ekf_correction.py
├── ekf_slam_project.py
├── test_motion_model.py
├── test_landmark_model.py
├── test_measurement_model.py
├── test_ekf_correction.py
├── test_ekf_slam_project.py
├── run_simulation.py
├── run_experiments.py
├── visualize.py
├── visualize_components.py
├── visualize_experiments.py
├── pyproject.toml
├── .gitignore
└── README.md
```

## Experimental Evaluation

The experimental framework is designed to compare four approaches:

- Conventional odometry.
- Original NAIL101 EKF-SLAM.
- Extended EKF-SLAM.
- Measurement-noise-calibrated EKF-SLAM.

The evaluation uses separate calibration and test seeds to investigate the robustness of the algorithm under different measurement noise configurations.

### Evaluation Metrics

- Localization RMSE.
- Landmark mapping RMSE.
- Final robot position error.
- Position uncertainty.
- Landmark discovery.
- Measurement corrections.
- Computational time.
- Covariance stability.

## Initial Simulation Results

| Metric | Result |
|---|---:|
| Total robot movements | 28 |
| Odometry RMSE | 9.5432 |
| EKF-SLAM RMSE | 10.2068 |
| Landmark mapping RMSE | 19.1561 |
| Final odometry error | 11.385 |
| Final EKF-SLAM error | 1.780 |
| Initialized landmarks | 6/6 |
| Measurement corrections | 94 |
| Average processing time | 0.3267 ms |
| Final position error reduction | 84.37% |

The initial simulation successfully discovered all six landmarks and completed the robot trajectory. Although EKF-SLAM reduced the final position error by approximately 84.37%, its overall localization RMSE was 6.95% higher than conventional odometry.

Additional experiments investigate measurement noise calibration and performance across multiple random seeds.

## Visualization

The project includes visualization scripts for the following:

- Robot motion prediction.
- Landmark initialization.
- Measurement prediction.
- EKF correction and uncertainty reduction.
- Actual and estimated robot trajectories.
- Landmark mapping and uncertainty ellipses.
- Localization error over time.
- Covariance matrix heatmap.
- RMSE comparison.
- Landmark discovery.
- Measurement noise calibration.
- Computational time.
- Multi-seed experimental comparison.

All generated figures are saved in PNG and PDF formats.

## Testing and Validation

The implementation has been validated through the following tests:

- Original NAIL101 unit tests (18/18 passed).
- Robot motion prediction.
- Landmark initialization.
- Landmark cross-covariance.
- Measurement prediction.
- Analytical and numerical Jacobian verification.
- Kalman correction.
- Measurement error reduction.
- Covariance symmetry and stability.
- Complete EKF-SLAM integration.

## Technologies Used

- Python 3.11
- NumPy
- SciPy
- Pandas
- Matplotlib
- Shapely
- Pytest
- NAIL101
- Visual Studio Code
- Windows PowerShell

## Installation

Create a virtual environment:

```powershell
py -3.11 -m venv .venv
```

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install numpy scipy pandas matplotlib shapely pytest
```

## Execution

### Environment Verification

```powershell
python check_environment.py
```

### Unit Tests

```powershell
python -m pytest .\tests\ekf_slam_test.py -v
```

### Implementation Tests

```powershell
python test_motion_model.py
python test_landmark_model.py
python test_measurement_model.py
python test_ekf_correction.py
python test_ekf_slam_project.py
```

### Simulation and Experiments

```powershell
python run_simulation.py
python run_experiments.py
```

### Generate Visualizations

```powershell
python visualize.py
python visualize_components.py
python visualize_experiments.py
```

## Results

Simulation and experimental results are stored in the `results/` directory. Generated graphs and visualizations are stored in the `figures/` directory.

## Limitations and Future Work

- Investigate non-Gaussian sensor noise.
- Improve measurement noise calibration.
- Reduce landmark surface measurement bias.
- Implement nonlinear velocity-based motion models.
- Evaluate larger environments and different robot trajectories.
- Implement unknown landmark correspondence.
- Compare EKF-SLAM with FastSLAM and GraphSLAM.

## Academic Information

**Course:** Probabilistic Robotics (NAIL101)

**Department:** Department of Theoretical Computer Science and Mathematical Logic

**Faculty:** Faculty of Mathematics and Physics

**University:** Charles University, Prague, Czech Republic

**Author:** Muhammad Mohsin Siddiqi

**Year:** 2026

## Acknowledgments

This project uses the NAIL101 simulation environment and EKF-SLAM lecture materials provided by Marta Vomlelová as part of the Probabilistic Robotics course at Charles University.
