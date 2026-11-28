
import numpy as np
import matplotlib.pyplot as plt

from nail101.environment import demo_book_dots

np.random.seed(42)

# Initialize the NAIL101 environment
env = demo_book_dots()

print("Environment initialized successfully")

print("\nInitial robot pose:")
print("X:", env.robot.x)
print("Y:", env.robot.y)
print("Theta:", env.robot.theta)

print("\nEnvironment bounds:", env.bounds)
print("Number of landmarks:", len(env.map))

# Display landmark information
print("\nLandmarks:")

for i, feature in enumerate(env.map):
    center = feature.shape.centroid

    print(
        f"Landmark {i + 1}: "
        f"x={center.x:.2f}, "
        f"y={center.y:.2f}, "
        f"signature={feature.signature}"
    )

# Obtain sensor measurements
measurements = env.sense_round()

valid_measurements = [
    z for z in measurements if z[2] is not None
]

print("\nTotal sensor measurements:", len(measurements))
print("Valid measurements:", len(valid_measurements))

# Visualize the environment
env.plot_surrounding(env.robot, sense=True)

plt.show()
