# EKF-SLAM in NAIL101 Environment

## Project Overview

This project implements Extended Kalman Filter Simultaneous Localization and Mapping (EKF-SLAM) in the NAIL101 robotics simulation environment.

The objective is to simultaneously estimate the robot's position and construct a map of an unknown environment using noisy motion and sensor measurements.

## Implementation

- Robot motion prediction.
- Landmark initialization.
- Measurement prediction and Jacobian calculation.
- Kalman gain and EKF correction.
- Joint state and covariance estimation.
- Landmark correspondence.
- Robot trajectory estimation.
- Measurement noise calibration.
- Experimental evaluation and visualization.

## Experimental Results

| Metric | Result |
|---|---:|
| Robot movements | 28 |
| Odometry RMSE | 9.5432 |
| EKF-SLAM RMSE | 10.2068 |
| Landmark mapping RMSE | 19.1561 |
| Initialized landmarks | 6/6 |
| Measurement corrections | 94 |
| Average processing time | 0.3267 ms |
| Final odometry error | 11.385 |
| Final EKF-SLAM error | 1.780 |

EKF-SLAM successfully discovered all six landmarks and reduced the final position error by approximately 84.37%, although its overall localization RMSE was higher than odometry in the initial simulation.

## Visualization

The project includes visualization scripts for:

- Robot trajectory comparison.
- Landmark mapping and uncertainty.
- Localization error.
- Covariance matrix heatmap.
- RMSE comparison.
- Landmark discovery.
- Computational time.
- Measurement noise calibration.
- Multi-seed experimental comparison.

Results and figures are stored in the `results/` and `figures/` directories.

## Technologies Used

Python, NumPy, SciPy, Pandas, Matplotlib, Shapely, Pytest, NAIL101, Visual Studio Code, and Windows PowerShell.

## Academic Information

**Course:** Probabilistic Robotics (NAIL101)

**University:** Charles University

**Faculty:** Faculty of Mathematics and Physics

**Student:** Muhammad Mohsin Siddiqi

**Year:** 2026

## Acknowledgments

This project uses the NAIL101 simulation environment developed by Marta Vomlelová.

Parking data provided by David Obdržálek.
