"""Probability calibration.

Draws the reliability diagram of a miscalibrated model and repairs its
probabilities with temperature scaling, Platt scaling or isotonic regression.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DISTORTION = "over-confident"   # over-confident, under-confident, shifted, none
METHOD = "none"                 # none, temperature, platt, isotonic
CALIBRATION_SIZE = 800          # held-out cases used to fit the repair, 50 to 3000
BINS = 10
SEED = 3

DISTORTIONS = {                 # true logit -> logit reported by the model
    "over-confident": lambda z: 3 * z,
    "under-confident": lambda z: 0.4 * z,
    "shifted": lambda z: z + 1.2,
    "none": lambda z: z,
}


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sample(n, rng):
    """Outcomes follow the true logit; we only get to see the distorted one."""
    true_logit = rng.normal(0, 1.6, n)
    y = (rng.random(n) < sigmoid(true_logit)).astype(float)
    return DISTORTIONS[DISTORTION](true_logit), y


def log_loss(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit_temperature(z, y):
    temperatures = np.exp(np.arange(-2, 2.005, 0.01))
    T = min(temperatures, key=lambda T: log_loss(sigmoid(z / T), y))
    return lambda z_new: sigmoid(z_new / T), f"T = {T:.2f}"


def fit_platt(z, y):
    """Logistic regression with one input, by Newton's method with step halving."""
    Z, w = np.c_[z, np.ones(len(z))], np.zeros(2)
    for _ in range(50):
        p = sigmoid(Z @ w)
        curvature = (Z * (p * (1 - p))[:, None]).T @ Z + 1e-9 * np.eye(2)
        step = np.linalg.solve(curvature, Z.T @ (p - y))
        while log_loss(sigmoid(Z @ (w - step)), y) > log_loss(p, y) + 1e-12:
            step /= 2                                  # a full step can overshoot and diverge
        w = w - step
    return lambda z_new: sigmoid(w[0] * z_new + w[1]), f"a = {w[0]:.2f}, b = {w[1]:.2f}"


def fit_isotonic(z, y):
    """Pool adjacent violators: merge neighbouring blocks until their averages increase."""
    blocks = []                                        # [left edge, sum of outcomes, count]
    for z_i, y_i in sorted(zip(z, y)):
        blocks.append([z_i, y_i, 1])
        while len(blocks) > 1 and blocks[-2][1] / blocks[-2][2] >= blocks[-1][1] / blocks[-1][2]:
            _, total, count = blocks.pop()
            blocks[-1][1] += total
            blocks[-1][2] += count
    left, total, count = np.array(blocks).T
    level = np.clip(total / count, 1e-4, 1 - 1e-4)
    return lambda z_new: level[np.maximum(0, np.searchsorted(left, z_new, "right") - 1)], f"{len(left)} steps"


METHODS = {"none": lambda z, y: (sigmoid, "-"), "temperature": fit_temperature,
           "platt": fit_platt, "isotonic": fit_isotonic}


def reliability(p, y):
    """Per bin: mean prediction, actual frequency and count. Plus the weighted gap (ECE)."""
    index = np.minimum((p * BINS).astype(int), BINS - 1)
    count = np.bincount(index, minlength=BINS)
    conf = np.bincount(index, p, BINS) / np.maximum(count, 1)
    freq = np.bincount(index, y, BINS) / np.maximum(count, 1)
    return conf, freq, count, np.sum(count / len(p) * abs(freq - conf))


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
z_cal, y_cal = sample(CALIBRATION_SIZE, rng)
z_test, y_test = sample(4000, rng)

print(f"model: {DISTORTION};  repair fitted on {CALIBRATION_SIZE} cases, measured on 4000 others")
print("method         ECE     Brier    accuracy   fitted")
for name, fit in METHODS.items():
    repair, info = fit(z_cal, y_cal)
    p = repair(z_test)
    print(f"{name:<12} {reliability(p, y_test)[3]:.3f}   {np.mean((p - y_test)**2):.4f}   "
          f"{np.mean((p > 0.5) == y_test):.1%}      {info}" + ("   <- drawn" if name == METHOD else ""))

repair, _ = METHODS[METHOD](z_cal, y_cal)
results = [("model as it is", "C0" if METHOD == "none" else "0.6", reliability(sigmoid(z_test), y_test))]
if METHOD != "none":
    results.append((f"after the {METHOD} repair", "C0", reliability(repair(z_test), y_test)))

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.5, 8.5), height_ratios=[3.6, 1], sharex=True,
                                  layout="constrained")
centers, width = (np.arange(BINS) + 0.5) / BINS, 0.84 / BINS / len(results)
for i, (label, color, (conf, freq, count, ece)) in enumerate(results):
    ok = count > 5                                     # a handful of cases says nothing about a frequency
    top.plot(conf[ok], freq[ok], "o-", color=color, lw=2.2, label=f"{label} (ECE {ece:.3f})")
    bottom.bar(centers + (i - (len(results) - 1) / 2) * width, count / len(y_test), width, color=color)
top.bar(centers[ok], freq[ok], 0.92 / BINS, color="C0", alpha=0.2)
top.plot([0, 1], [0, 1], "--", color="k", lw=1, label="perfect calibration")
if METHOD != "none":
    z = np.linspace(-8, 8, 400)
    top.plot(sigmoid(z), repair(z), ":", color="C1", lw=2, label="map: model → repaired probability")
top.set(title=f"reliability diagram: {DISTORTION} model", ylabel="actual frequency", xlim=(0, 1), ylim=(0, 1))
top.legend(loc="upper left")
bottom.set(xlabel="predicted probability", ylabel="share of cases")
plt.show()
