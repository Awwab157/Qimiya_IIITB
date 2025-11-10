import numpy as np
import matplotlib.pyplot as plt

# === Parameters ===
num_steps = 500       # number of steps per walk
num_trials = 5000   # number of independent walks

# === Simulation ===
# Each step is +1 (heads) or -1 (tails) with equal probability
rng = np.random.default_rng(42)
steps = rng.choice([-1, 1], size=(num_trials, num_steps))

# Cumulative sum gives positions over time
positions = np.cumsum(steps, axis=1)

# Empirical RMS displacement at each step
empirical_rms = np.sqrt(np.mean(positions**2, axis=0))

# Theoretical RMS displacement = sqrt(n)
steps_range = np.arange(1, num_steps + 1)
theoretical_rms = np.sqrt(steps_range)

# === Plotting ===
plt.figure(figsize=(8, 5))
plt.plot(steps_range, theoretical_rms, label="Theoretical RMS = √n", linewidth=2)
plt.plot(steps_range, empirical_rms, label=f"Empirical RMS ({num_trials} trials)", linestyle='--')
plt.xlabel("Number of steps (n)")
plt.ylabel("RMS displacement")
plt.title("1D Classical Random Walk: RMS Displacement vs Steps")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()