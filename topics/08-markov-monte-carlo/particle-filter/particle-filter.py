"""Particle filter: tracking a robot with a cloud of guesses.

The robot drives among three beacons and only measures its distance to the nearest one. A cloud
of particles is moved, weighted by the measurement and resampled, until it settles on the robot.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

# --- knobs (same as on the page) ---------------------------------------
N = 500              # number of particles, 20 to 2000
SENSOR_NOISE = 0.3   # sd of the distance measurement, 0.05 to 1.5
MOTION_NOISE = 0.08  # sd of the random jitter of each particle, 0.01 to 0.5
RESAMPLE = True      # resample when N_eff < N/2
STEPS = 60
SNAPSHOTS = (1, 8, 50)  # time steps to draw
SEED = 1

BEACONS = np.array([[2, 2], [8, 3], [5, 8]])
rng = np.random.default_rng(SEED)


def nearest_distance(points):
    """What the sensor would read (without noise) at each point."""
    return np.linalg.norm(points[:, None] - BEACONS[None], axis=-1).min(axis=1)


def walls(points):
    return np.clip(points, 0.3, 9.7)


def effective_size(w):
    return 1 / np.sum(w**2)


def systematic_resampling(particles, w):
    """Copy each particle about N * weight times: N evenly spaced pointers into the stacked weights."""
    pointers = (rng.random() + np.arange(N)) / N
    chosen = np.searchsorted(np.cumsum(w), pointers)
    return particles[np.minimum(chosen, N - 1)], np.full(N, 1 / N)


# --- run the filter -----------------------------------------------------
robot = np.array([5.0, 5.0])
particles = rng.uniform(0, 10, (N, 2))  # at the start the robot could be anywhere
w = np.full(N, 1 / N)
angle, errors, sizes, snapshots, resampled = 0.0, [], [], {}, 0

for t in range(1, STEPS + 1):
    # 1. move: the robot drives; every particle makes the same move plus some noise
    angle += 0.12
    velocity = 0.35 * np.array([np.cos(angle), np.sin(0.7 * angle)])
    robot = walls(robot + velocity)
    particles = walls(particles + velocity + rng.normal(0, MOTION_NOISE, (N, 2)))

    # 2. weight: how well does each particle explain the measurement?
    z = nearest_distance(robot[None])[0] + rng.normal(0, SENSOR_NOISE)
    w = w * np.exp(-0.5 * ((z - nearest_distance(particles)) / SENSOR_NOISE) ** 2) + 1e-300
    w /= w.sum()
    sizes.append(effective_size(w))

    # 3. resample when too few particles carry the weight
    if RESAMPLE and effective_size(w) < N / 2:
        particles, w = systematic_resampling(particles, w)
        resampled += 1

    estimate = w @ particles
    errors.append(np.linalg.norm(estimate - robot))
    if t in SNAPSHOTS:
        snapshots[t] = (robot, z, particles, w, estimate)

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(10.5, 6.6), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1.75, 1])
axes = top.subplots(1, len(snapshots), squeeze=False)[0]
for ax, (t, (truth, z, cloud, weight, guess)) in zip(axes, snapshots.items()):
    for b in BEACONS:
        ax.add_patch(Circle(b, abs(z), fill=False, ls="--", color="0.6"))
    ax.scatter(*cloud.T, s=3 + 40 * weight / weight.max(), color="C0", alpha=0.35, lw=0, label="particles")
    ax.plot(*BEACONS.T, "s", color="C3", ms=8, label="beacons")
    ax.plot(*truth, "o", color="C1", mec="white", ms=12, label="robot")
    ax.plot(*guess, "x", color="k", ms=9, mew=2.5, label="estimate")
    ax.set(title=f"step {t}: measured distance {z:.2f}", xlim=(0, 10), ylim=(0, 10), aspect="equal")
handles, labels = ax.get_legend_handles_labels()
top.legend(handles, labels, loc="outside lower center", ncols=4)

left, right = bottom.subplots(1, 2)
steps = np.arange(1, STEPS + 1)
left.plot(steps, errors, color="k")
left.set(title="distance between estimate and robot", xlabel="time step", ylim=(0, None))
right.plot(steps, sizes, color="C0", label="N_eff after weighting")
right.axhline(N / 2, color="C1", ls="--", label="N/2: resample below this line")
right.set(title="effective number of particles", xlabel="time step", ylim=(0, 1.3 * N))
right.legend(loc="upper left", ncols=2)

print(f"steps                  {STEPS}, resampled {resampled} times")
print(f"N_eff at step 4        {sizes[min(3, STEPS - 1)]:.1f} / {N}")
print(f"N_eff at the end       {sizes[-1]:.1f} / {N}")
print(f"estimate error         {errors[min(3, STEPS - 1)]:.2f} at step 4, {errors[-1]:.2f} at the end")
print(f"mean error (last 20)   {np.mean(errors[-20:]):.2f}")
plt.show()
