
import numpy as np
import pandas as pd

from pathlib import Path
from time import perf_counter

from nail101.environment import demo_book_dots
from nail101.interface import Control_xy

from ekf_slam_project import EKFSLAM

np.random.seed(42)

# Create output directories
Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)

# Initialize environment
env = demo_book_dots()

initial_pose = np.array([
    env.robot.x,
    env.robot.y,
    env.robot.theta
], dtype=float)

# Assumed measurement noise covariance
Q = np.diag([
    64.0,
    0.001,
    0.001
])

# Initialize EKF-SLAM
slam = EKFSLAM(
    initial_pose=initial_pose,
    n_landmarks=len(env.map),
    motion=env.motion,
    Q=Q
)

# Initialize odometry
odometry = initial_pose.copy()

# Define a rectangular robot trajectory
controls = (
    [[35, 0]] * 9
    + [[0, 35]] * 5
    + [[-35, 0]] * 9
    + [[0, -35]] * 5
)

records = []

# Process initial observations
slam.update(env.sense_round())

records.append({
    "step": 0,
    "true_x": initial_pose[0],
    "true_y": initial_pose[1],
    "odometry_x": odometry[0],
    "odometry_y": odometry[1],
    "ekf_x": slam.mean[0],
    "ekf_y": slam.mean[1],
    "odometry_error": 0.0,
    "ekf_error": 0.0,
    "position_uncertainty": 0.0,
    "landmarks": slam.initialized_count,
    "corrections": slam.correction_count,
    "time_ms": 0.0
})

print("Starting EKF-SLAM simulation")
print("Total movements:", len(controls))

for step, control in enumerate(
    controls, start=1
):

    control = np.asarray(
        control, dtype=float
    )

    # Move the actual robot
    env.move(Control_xy(*control))

    true_pose = np.array([
        env.robot.x,
        env.robot.y,
        env.robot.theta
    ])

    # Odometry prediction
    odometry = (
        env.motion.A @ odometry
        + env.motion.B @ control
    )

    # Obtain actual simulated sensor readings
    measurements = env.sense_round()

    # EKF prediction and correction
    start = perf_counter()

    slam.predict(control)
    slam.update(measurements)

    elapsed = (
        perf_counter() - start
    ) * 1000

    estimated_pose = slam.get_robot_pose()

    # Calculate localization errors
    odometry_error = np.linalg.norm(
        true_pose[:2] - odometry[:2]
    )

    ekf_error = np.linalg.norm(
        true_pose[:2] - estimated_pose[:2]
    )

    uncertainty = np.trace(
        slam.sigma[:2, :2]
    )

    records.append({
        "step": step,
        "true_x": true_pose[0],
        "true_y": true_pose[1],
        "odometry_x": odometry[0],
        "odometry_y": odometry[1],
        "ekf_x": estimated_pose[0],
        "ekf_y": estimated_pose[1],
        "odometry_error": odometry_error,
        "ekf_error": ekf_error,
        "position_uncertainty": uncertainty,
        "landmarks": slam.initialized_count,
        "corrections": slam.correction_count,
        "time_ms": elapsed
    })

    print(
        f"Step {step:02d} | "
        f"Odometry error: {odometry_error:.3f} | "
        f"EKF error: {ekf_error:.3f} | "
        f"Landmarks: {slam.initialized_count}"
    )

# Save trajectory results
df = pd.DataFrame(records)

df.to_csv(
    "results/simulation_results.csv",
    index=False
)

# Compare true and estimated landmarks
landmark_records = []

estimated_landmarks = slam.get_landmarks()

for feature in env.map:

    signature = float(feature.signature)

    center = feature.shape.centroid

    true_position = np.array([
        center.x,
        center.y
    ])

    if signature not in estimated_landmarks:
        continue

    estimated_position = (
        estimated_landmarks[signature]
    )

    error = np.linalg.norm(
        true_position - estimated_position
    )

    j = slam.landmark_slots[signature]
    idx = 3 + 3 * j

    landmark_records.append({
        "signature": signature,
        "true_x": true_position[0],
        "true_y": true_position[1],
        "estimated_x": estimated_position[0],
        "estimated_y": estimated_position[1],
        "mapping_error": error,
        "cov_xx": slam.sigma[idx, idx],
        "cov_xy": slam.sigma[idx, idx + 1],
        "cov_yy": slam.sigma[idx + 1, idx + 1]
    })

landmark_df = pd.DataFrame(landmark_records)

landmark_df.to_csv(
    "results/landmark_results.csv",
    index=False
)

# Save final covariance and state
np.save(
    "results/covariance_matrix.npy",
    slam.sigma
)

np.save(
    "results/final_state.npy",
    slam.mean
)

np.save(
    "results/innovations.npy",
    np.asarray(slam.innovation_history)
)

# Calculate RMSE
odometry_rmse = np.sqrt(
    np.mean(df["odometry_error"] ** 2)
)

ekf_rmse = np.sqrt(
    np.mean(df["ekf_error"] ** 2)
)

mapping_rmse = (
    np.sqrt(
        np.mean(
            landmark_df["mapping_error"] ** 2
        )
    )
    if not landmark_df.empty
    else np.nan
)

# Final evaluation
print("\n" + "=" * 50)
print("FINAL SIMULATION RESULTS")
print("=" * 50)

print(f"Total movements: {len(controls)}")

print(
    f"Odometry RMSE: {odometry_rmse:.4f}"
)

print(
    f"EKF-SLAM RMSE: {ekf_rmse:.4f}"
)

print(
    f"Landmark mapping RMSE: {mapping_rmse:.4f}"
)

print(
    f"Initialized landmarks: "
    f"{slam.initialized_count}/{len(env.map)}"
)

print(
    f"Measurement corrections: "
    f"{slam.correction_count}"
)

print(
    f"Average EKF processing time: "
    f"{df['time_ms'].iloc[1:].mean():.4f} ms"
)

if odometry_rmse > 0:

    improvement = (
        (odometry_rmse - ekf_rmse)
        / odometry_rmse
    ) * 100

    print(
        f"Localization improvement: "
        f"{improvement:.2f}%"
    )

print("\nResults saved inside results/")
print("Simulation completed successfully")
