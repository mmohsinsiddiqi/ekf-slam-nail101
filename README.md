
# Robust Adaptive EKF-SLAM

## Dynamic Robot Localization and Mapping Under Changing Sensor Noise

## 1. Project Overview

This project implements and evaluates Extended Kalman Filter Simultaneous Localization and Mapping (EKF-SLAM) using the NAIL101 probabilistic robotics simulation environment.

The project investigates robot localization and landmark mapping under dynamically changing sensor noise.

Three EKF-SLAM implementations are compared:

- Standard EKF-SLAM
- Adaptive EKF-SLAM
- Robust Adaptive EKF-SLAM

The implementation extends standard EKF-SLAM with adaptive measurement covariance, statistical outlier rejection, tentative landmark tracking, and robust landmark initialization using multiple consistent observations.

---

## 2. Project Objectives

- Implement robot localization using an Extended Kalman Filter.
- Construct and update an estimated landmark map.
- Support multiple robot trajectories.
- Adapt measurement covariance under changing sensor noise.
- Detect and reject inconsistent observations.
- Improve landmark initialization under noisy conditions.
- Provide adjustable sensor and EKF parameters.
- Evaluate localization and mapping performance.
- Develop an interactive simulation environment.

---

## 3. Implemented Algorithms

| Algorithm | Adaptive Covariance | Outlier Rejection | Robust Initialization |
|---|---|---|---|
| Standard EKF-SLAM | No | No | No |
| Adaptive EKF-SLAM | Yes | Yes | No |
| Robust Adaptive EKF-SLAM | Yes | Yes | Yes |

### Standard EKF-SLAM

The standard implementation performs motion prediction, landmark initialization, measurement correction, and covariance propagation using fixed measurement covariance.

### Adaptive EKF-SLAM

The adaptive implementation uses Normalized Innovation Squared (NIS) to evaluate measurement consistency.

Observations are accepted, down-weighted, or rejected according to chi-square thresholds.

### Robust Adaptive EKF-SLAM

The robust implementation extends adaptive EKF-SLAM by requiring multiple spatially consistent observations before initializing a landmark.

Unconfirmed landmarks are stored as tentative candidates.

---

## 4. Algorithm Architecture

```mermaid
flowchart TD
    A[Robot Movement] --> B[Motion Prediction]
    B --> C[Sensor Observations]
    C --> D{Known Landmark?}
    D -->|No| E[Tentative Landmark]
    E --> F{Sufficient Consistent Observations?}
    F -->|Yes| G[Initialize Landmark]
    F -->|No| H[Retain Tentative Candidate]
    D -->|Yes| I[Calculate Innovation and NIS]
    I --> J{Measurement Consistency}
    J -->|Consistent| K[Accept Measurement]
    J -->|Moderate| L[Increase Measurement Covariance]
    J -->|Extreme| M[Reject Measurement]
    K --> N[EKF Correction]
    L --> N
    G --> O[Updated State and Map]
    N --> O
    H --> O
    M --> O
    O --> A
```

---

## 5. Robot Trajectories

The simulation supports four robot movement patterns:

- Rectangular trajectory
- Circular trajectory
- Zigzag trajectory
- Random trajectory

The interactive simulator also implements live trajectory switching while retaining the current robot state and estimated landmark map.

---

## 6. Comparative Simulation Animations

### Rectangular Trajectory

![Rectangle](figures/dynamic/final_animations/rectangle_increasing_noise_seed_42.gif)

[MP4 Video](figures/dynamic/final_animations/rectangle_increasing_noise_seed_42.mp4)

### Circular Trajectory

![Circle](figures/dynamic/final_animations/circle_increasing_noise_seed_42.gif)

[MP4 Video](figures/dynamic/final_animations/circle_increasing_noise_seed_42.mp4)

### Zigzag Trajectory

![Zigzag](figures/dynamic/final_animations/zigzag_increasing_noise_seed_42.gif)

[MP4 Video](figures/dynamic/final_animations/zigzag_increasing_noise_seed_42.mp4)

### Random Trajectory

![Random](figures/dynamic/final_animations/random_increasing_noise_seed_42.gif)

[MP4 Video](figures/dynamic/final_animations/random_increasing_noise_seed_42.mp4)

---

## 7. Dynamic Sensor Noise

Four additional synthetic noise conditions are implemented.

| Noise Level | Range Noise SD | Bearing Noise SD | Outlier Probability |
|---|---:|---:|---:|
| Normal | 0 | 0.00 | 0% |
| Low | 15 | 0.02 | 5% |
| Medium | 40 | 0.08 | 15% |
| High | 100 | 0.20 | 30% |

Normal noise retains the original NAIL101 sensor noise without adding synthetic corruption.

### Dynamic Noise Scenarios

| Scenario | Noise Progression |
|---|---|
| Constant Normal | Normal → Normal → Normal → Normal |
| Constant High | High → High → High → High |
| Increasing Noise | Normal → Low → Medium → High |
| Decreasing Noise | High → Medium → Low → Normal |
| Sudden Changes | Normal → High → Normal → High |

---

## 8. Adaptive Measurement Covariance

The measurement consistency is evaluated using Normalized Innovation Squared:

$$
NIS = e_g^T S_g^{-1} e_g
$$

where the subscript g denotes the range and bearing components used for statistical gating.

| NIS Condition | Measurement Decision |
|---|---|
| NIS ≤ 5.991 | Accept |
| 5.991 < NIS ≤ 13.816 | Adapt covariance |
| NIS > 13.816 | Reject |

The calibrated measurement covariance is:

$$
Q =
\begin{bmatrix}
4096 & 0 & 0\\
0 & 0.01 & 0\\
0 & 0 & 0.001
\end{bmatrix}
$$

---

## 9. Robust Landmark Initialization

The robust algorithm stores tentative landmark observations before adding them to the estimated map.

The experimental configuration uses:

| Parameter | Value |
|---|---:|
| Minimum consistent observations | 3 |
| Landmark consistency radius | 100 |
| Maximum stored observations | 10 |

This approach reduces sensitivity to excessively noisy initial landmark measurements.

However, requiring multiple observations can delay landmark discovery and reduce overall map coverage.

---

## 10. Interactive Simulator

The interactive simulator supports:

- Selection between three EKF-SLAM algorithms.
- Selection between four robot trajectories.
- Live trajectory switching.
- Dynamic sensor noise adjustment.
- Individual sensor probability adjustment.
- Adjustable EKF measurement covariance.
- Adjustable acceptance and rejection thresholds.
- Tentative and confirmed landmark visualization.
- Covariance uncertainty ellipses.
- Real-time localization error visualization.
- Start, Pause, Step, Reset, and Save controls.

### Original Sensor Parameters

- z_hit
- z_short
- z_max
- z_rand
- sigma_hit
- lambda_short
- max_range

The sensor mixture probabilities are automatically normalized:

$$
z_{hit}+z_{short}+z_{max}+z_{rand}=1
$$

The final adjustable simulator currently uses two windows: the simulation dashboard and the parameter control window.

---

## 11. Final Independent Experimental Evaluation

The final evaluation uses previously unused random seeds.

| Experimental Parameter | Value |
|---|---:|
| Robot trajectories | 4 |
| Sensor noise scenarios | 5 |
| Test seeds | 301–310 |
| Paired simulation scenarios | 200 |
| EKF algorithm evaluations | 600 |

All three EKF algorithms receive identical robot movement commands and sensor observations within each paired experiment.

### Aggregate Performance

| Metric | Standard EKF | Adaptive EKF | Robust Adaptive EKF |
|---|---:|---:|---:|
| Localization RMSE | 8.8317 | 4.5281 | 4.5397 |
| Localization SD | 12.7224 | 2.5016 | 2.1579 |
| Mapping RMSE | 48.5147 | 92.1246 | 40.2977 |
| Final Position Error | 13.7380 | 6.7093 | 6.5759 |
| Landmark Coverage | 97.92% | 97.92% | 93.33% |
| Complete Maps | 175/200 | 175/200 | 150/200 |
| Processing Time (ms) | 0.3453 | 0.6610 | 0.5730 |

The odometry-only aggregate localization RMSE is 4.4850.

---

## 12. Experimental Visualizations

### Localization Performance

![Localization](figures/dynamic/final_evaluation/final_localization.png)

### Landmark Mapping Performance

![Mapping](figures/dynamic/final_evaluation/final_mapping.png)

### Complete-Map Accuracy

![Complete Mapping](figures/dynamic/final_evaluation/final_complete_mapping.png)

### Landmark Coverage

![Coverage](figures/dynamic/final_evaluation/final_landmark_coverage.png)

### Computational Performance

![Processing Time](figures/dynamic/final_evaluation/final_processing_time.png)

### Measurement Rejection

![Rejection](figures/dynamic/final_evaluation/final_rejection_rate.png)

### Measurement Adaptation

![Adaptation](figures/dynamic/final_evaluation/final_adaptation_rate.png)

### Increasing Sensor Noise

![Increasing Noise](figures/dynamic/final_evaluation/final_increasing_noise_evolution.png)

### Decreasing Sensor Noise

![Decreasing Noise](figures/dynamic/final_evaluation/final_decreasing_noise_evolution.png)

### Sudden Sensor Noise Changes

![Sudden Changes](figures/dynamic/final_evaluation/final_sudden_changes_evolution.png)

---

## 13. Key Findings

- Adaptive EKF-SLAM reduces aggregate localization RMSE by approximately 48.73% compared with standard EKF-SLAM.

- Robust Adaptive EKF-SLAM reduces aggregate localization RMSE by approximately 48.60% compared with standard EKF-SLAM.

- Robust landmark initialization reduces aggregate mapping RMSE by approximately 56.26% compared with adaptive EKF-SLAM.

- Under decreasing sensor noise, robust initialization reduces mapping RMSE by approximately 78.70%.

- Robust initialization achieves lower mapping RMSE in 29 out of 31 paired complete-map experiments under decreasing noise.

- All three EKF implementations achieve mean algorithm processing times below one millisecond per simulation cycle.

- Robust initialization introduces a trade-off between mapping accuracy and landmark discovery coverage.

---

## 14. Project Structure

```text
ekf-slam-nail101/
├── src/
│   └── nail101/
├── motion_model.py
├── landmark_model.py
├── measurement_model.py
├── ekf_correction.py
├── ekf_slam_project.py
├── adaptive_noise.py
├── adaptive_ekf_slam.py
├── robust_landmark.py
├── robust_ekf_slam.py
├── trajectory_generator.py
├── dynamic_sensor_noise.py
├── dynamic_simulation.py
├── calibrate_adaptive_noise.py
├── compare_noise_robustness.py
├── compare_robust_landmarks.py
├── interactive_slam.py
├── advanced_interactive_slam.py
├── final_interactive_slam.py
├── final_evaluation.py
├── final_animation.py
├── figures/
├── results/
├── tests/
├── index.html
└── README.md
```

---

## 15. Technologies

- Python 3.11
- NumPy
- SciPy
- Pandas
- Matplotlib
- NAIL101
- Pillow
- FFmpeg
- HTML
- CSS
- JavaScript
- Visual Studio Code
- Git and GitHub

---

## 16. Installation

Create a Python virtual environment:

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the local NAIL101 package and project dependencies:

```powershell
python -m pip install -e .
python -m pip install numpy scipy pandas matplotlib pillow imageio-ffmpeg
```

---

## 17. Execution

### Launch the Final Interactive Simulator

```powershell
python final_interactive_slam.py
```

### Run the Final Independent Evaluation

```powershell
python final_evaluation.py
```

### Run Comparative Noise Robustness Experiments

```powershell
python compare_noise_robustness.py
```

### Evaluate Robust Landmark Initialization

```powershell
python compare_robust_landmarks.py
```

### Generate Comparative Animations

```powershell
python final_animation.py --trajectory rectangle --scenario increasing_noise --format both
```

### Open the Project Website

```powershell
Invoke-Item .\index.html
```

Alternatively:

```powershell
python -m http.server 8000 --bind 127.0.0.1
```

Open http://localhost:8000 in a web browser.

---

## 18. Experimental Results

The complete experimental results are available in CSV format.

- [Final Results](results/dynamic/final_evaluation/final_results.csv)
- [Aggregate Summary](results/dynamic/final_evaluation/aggregate_summary.csv)
- [Overall Scenario Summary](results/dynamic/final_evaluation/overall_summary.csv)
- [Paired Algorithm Comparison](results/dynamic/final_evaluation/paired_comparison.csv)
- [Simulation Cycle History](results/dynamic/final_evaluation/final_cycle_history.csv)

---

## 19. Limitations

- Experiments are conducted in a simulated environment.
- Landmark correspondence relies on known sensor signatures.
- Robust initialization can reduce landmark coverage.
- Mapping RMSE of discovered landmarks must be interpreted alongside map completeness.
- Neither adaptive method outperforms odometry alone in aggregate localization RMSE.
- Adaptive and robust adaptive EKF-SLAM do not outperform the standard implementation in every individual experiment.
- Manual parameter adjustments and live trajectory switching require separate functional verification.
- Processing times exclude sensor generation and graphical rendering.

---

## 20. Future Work

- Adaptive landmark confirmation thresholds.
- Improved landmark reinitialization.
- Unknown landmark data association.
- Evaluation using real-world robotic datasets.
- Integration of all interactive controls into a single visualization dashboard.

---

## 21. Conclusion

This project demonstrates the implementation and evaluation of standard, adaptive, and robust adaptive EKF-SLAM under dynamically changing sensor noise.

Adaptive measurement covariance and statistical outlier rejection improve localization robustness compared with standard EKF-SLAM.

Multiple-observation landmark initialization improves aggregate mapping accuracy compared with adaptive EKF-SLAM, particularly when the simulation begins with high sensor noise.

The interactive simulator enables dynamic exploration of robot trajectories, sensor probabilities, measurement covariance, and landmark mapping.

---


## Academic Information

**Course:** Probabilistic Robotics (NAIL101)

**University:** Charles University

**Faculty:** Faculty of Mathematics and Physics

**Author:** Muhammad Mohsin Siddiqi

**Year:** 2026

## Acknowledgments


This project uses the NAIL101 simulation environment developed by Marta Vomlelová.

Parking data provided by David Obdržálek.

ChatGPT was used to assist with implementation development, debugging, testing, visualization, and documentation.

The original NAIL101 package and its associated licensing and attribution are retained.
