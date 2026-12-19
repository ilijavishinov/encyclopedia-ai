"""Kalman filter.

Tracks a moving object from noisy position measurements: predict where it goes next,
then correct the prediction with the new measurement, weighted by how uncertain each one is.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PROCESS_NOISE = 0.03     # variance of the random acceleration per step
MEASUREMENT_SD = 1.0     # standard deviation of the position measurements
Q_FACTOR = 1.0           # process noise the filter assumes, as a multiple of the true one
R_FACTOR = 1.0           # measurement noise variance the filter assumes, same idea
DROPOUT = 0.0            # share of steps without any measurement
STEPS = 30
SEED = 2

# One axis has the state (position, velocity). The x and y axes are independent and share
# the same matrices, so the state is a 2 x 2 array: rows position/velocity, columns x/y.
F = np.array([[1.0, 1.0], [0.0, 1.0]])   # position += velocity, velocity stays
H = np.array([[1.0, 0.0]])               # we measure the position only
PUSH = np.array([[0.5], [1.0]])          # what a random acceleration does to position and velocity
Q = PROCESS_NOISE * Q_FACTOR * PUSH @ PUSH.T
R = MEASUREMENT_SD**2 * R_FACTOR


def simulate(rng):
    truth = [np.array([[0, 0], [0.3, 0.15]])]
    measured = []
    for _ in range(STEPS):
        acceleration = rng.normal(0, np.sqrt(PROCESS_NOISE), (1, 2))
        truth.append(F @ truth[-1] + PUSH @ acceleration)
        z = H @ truth[-1] + rng.normal(0, MEASUREMENT_SD, (1, 2))
        measured.append(z if rng.random() >= DROPOUT else np.full((1, 2), np.nan))
    return np.array(truth[1:]), np.array(measured)


def predict(x, P):
    """Move the estimate forward; the uncertainty grows by Q."""
    return F @ x, F @ P @ F.T + Q


def update(x, P, z):
    """Blend in the measurement z; the gain K says how far to move towards it."""
    S = H @ P @ H.T + R              # uncertainty of (measurement - prediction)
    K = P @ H.T / S
    return x + K @ (z - H @ x), (np.eye(2) - K @ H) @ P, K[0, 0]


# --- run the filter -----------------------------------------------------
truth, measured = simulate(np.random.default_rng(SEED))
x, P = np.zeros((2, 2)), np.diag([10.0, 1.0])   # vague first guess
estimates, variances, gains, sawtooth = [], [], [], []
for t, z in enumerate(measured, 1):
    x_pred, P_pred = predict(x, P)
    x, P, gain = (x_pred, P_pred, np.nan) if np.isnan(z).any() else update(x_pred, P_pred, z)
    estimates.append(x[0])
    variances.append(P[0, 0])
    gains.append(gain)
    sawtooth += [(t - 0.5, P_pred[0, 0]), (t, P[0, 0])]
estimates, sd = np.array(estimates), np.sqrt(variances)
position = truth[:, 0]
measured = measured[:, 0]
seen = np.array(gains)[~np.isnan(gains)]   # gains of the steps with a measurement


def rms_error(track):
    return np.sqrt(np.nanmean(((track - position) ** 2).sum(1)))


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["path", "path"], ["x", "doubt"]], figsize=(9, 8.5), height_ratios=[1.5, 1],
                             width_ratios=[1.4, 1], layout="constrained")
ax["path"].plot(*position.T, color="0.5", lw=2, label="true path")
ax["path"].plot(*measured.T, "o", ms=4, color="C1", alpha=0.7, label="measurements")
ax["path"].plot(*estimates.T, color="C0", lw=2.5, label="Kalman estimate")
ax["path"].add_patch(plt.Circle(x_pred[0], 2 * np.sqrt(P_pred[0, 0]), fill=False, ls="--", color="C6",
                                label="2σ before the last measurement"))
ax["path"].add_patch(plt.Circle(x[0], 2 * sd[-1], color="C0", alpha=0.2, label="2σ after it"))
ax["path"].annotate("", x[0] + 3 * x[1], x[0], arrowprops=dict(arrowstyle="->", color="C0", lw=1.5))
ax["path"].plot(*position[-1], "ko", label="true position now")
ax["path"].set(title="tracking in the plane (arrow: estimated velocity)", xlabel="x", ylabel="y")
ax["path"].set_aspect("equal", adjustable="datalim")
ax["path"].legend(loc="best")

t = np.arange(1, STEPS + 1)
ax["x"].fill_between(t, estimates[:, 0] - 2 * sd, estimates[:, 0] + 2 * sd, color="C0", alpha=0.2,
                     label="estimate ± 2σ")
ax["x"].plot(t, position[:, 0], color="0.5", lw=2, label="truth")
ax["x"].plot(t, measured[:, 0], "o", ms=4, color="C1", label="measurements")
ax["x"].plot(t, estimates[:, 0], color="C0", lw=2)
ax["x"].set(title="x-position over time", xlabel="t")
ax["x"].legend()
when, variance = np.array(sawtooth).T
ax["doubt"].plot(when, np.sqrt(variance), color="C6", lw=1.5)
ax["doubt"].set(title="σ of the position: grows with each\nprediction, shrinks with each update",
                xlabel="t", ylim=(0, None))

print(f"step                       {STEPS}")
print(f"Kalman gain K (position)   {seen[-1] if len(seen) else np.nan:.3f}")
print(f"RMS error: raw             {rms_error(measured) if len(seen) else np.nan:.2f}")
print(f"RMS error: filter          {rms_error(estimates):.2f}")
plt.show()
