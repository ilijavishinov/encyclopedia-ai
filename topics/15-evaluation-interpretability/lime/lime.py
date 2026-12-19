"""LIME: explaining one prediction with a local linear model.

Draws random variations of one case, asks the black box about them, and fits a linear model
in which near variations count more. Shows how the result depends on the kernel width.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BLACK_BOX = "wavy"     # wavy, island, logistic
CASE = (-0.2, 0.15)    # temperature and vibration of the case to explain
AROUND = "case"        # case, average: where the random variations are centred
WIDTH = 0.4            # kernel width sigma
SAMPLES = 300          # number of variations
REPEATS = 20           # repeated runs for the uncertainty bands
SEED = 1


def sigmoid(t):
    return 1 / (1 + np.exp(-t))


BOXES = {              # failure risk from temperature a and vibration b
    "wavy": lambda a, b: sigmoid(3.2 * (b - 0.9 * np.sin(2.1 * a))),
    "island": lambda a, b: sigmoid(5 * (1.1 - np.hypot(0.9 * a, b))),
    "logistic": lambda a, b: sigmoid(1.4 * a + 0.8 * b),
}
f = BOXES[BLACK_BOX]
case = np.array(CASE)
centre = case if AROUND == "case" else np.zeros(2)
rng = np.random.default_rng(SEED)


def closeness(Z, width):
    return np.exp(-np.sum((Z - case) ** 2, axis=1) / width**2)


def surrogate(Z, width):
    """Weighted least squares: f(z) is about c0 + c1 (a - a0) + c2 (b - b0)."""
    w, y = closeness(Z, width), f(*Z.T)
    A = np.c_[np.ones(len(Z)), Z - case]
    root = np.sqrt(w)[:, None]                 # weights enter least squares as their square root
    c = np.linalg.lstsq(root * A, root[:, 0] * y, rcond=None)[0]
    unexplained = np.average((y - A @ c) ** 2, weights=w)
    r2 = 1 - unexplained / np.average((y - np.average(y, weights=w)) ** 2, weights=w)
    return c, r2, w.sum() ** 2 / np.sum(w**2)


def infinite_samples(width):
    """The limit: slope of f averaged over a Gaussian cloud, computed as E[noise * f] / spread."""
    spread = 1 / np.sqrt(1 + 2 / width**2)
    middle = centre + (case - centre) * (2 / width**2) * spread**2
    u = np.linspace(-3.5, 3.5, 41)
    U, V = np.meshgrid(u, u)
    w = np.exp(-(U**2 + V**2) / 2)
    y = f(middle[0] + spread * U, middle[1] + spread * V)
    return np.array([np.sum(w * U * y), np.sum(w * V * y)]) / w.sum() / spread


# --- compute ------------------------------------------------------------
Z = centre + rng.normal(size=(SAMPLES, 2))
c, r2, effective = surrogate(Z, WIDTH)
widths = np.geomspace(0.15, 5, 22)
limit = np.array([infinite_samples(s) for s in widths])
runs = [centre + rng.normal(size=(SAMPLES, 2)) for _ in range(REPEATS)]
repeated = np.array([[surrogate(R, s)[0][1:] for R in runs] for s in widths])   # width, run, coefficient
band = np.quantile(repeated, [0.05, 0.95], axis=1)
at_width = np.array([surrogate(R, WIDTH)[0][1:] for R in runs])

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), width_ratios=[1.25, 1], layout="constrained")
A, B = np.meshgrid(np.linspace(-3.2, 3.2, 200), np.linspace(-2.2, 2.2, 150))
left.imshow(f(A, B), origin="lower", extent=(-3.2, 3.2, -2.2, 2.2), cmap="RdBu_r", vmin=0, vmax=1, alpha=0.45,
            aspect="auto")
left.contour(A, B, f(A, B), levels=[0.5], colors="k", linewidths=2)
if np.hypot(*c[1:]) > 1e-3:
    left.contour(A, B, c[0] + c[1] * (A - case[0]) + c[2] * (B - case[1]), levels=[0.5], colors="k",
                 linestyles="--")
left.scatter(*Z.T, s=1 + 45 * closeness(Z, WIDTH), c=f(*Z.T), cmap="RdBu_r", vmin=0, vmax=1, edgecolor="0.5",
             lw=0.3)
left.plot(*case, "k*", ms=16)
left.grid(False)
left.set(title="solid: true 50% boundary, dashed: LIME's", xlabel="temperature", ylabel="vibration",
         xlim=(-3.2, 3.2), ylim=(-2.2, 2.2))
for j, (name, color) in enumerate([("temperature", "C2"), ("vibration", "C6")]):
    right.fill_between(widths, band[0, :, j], band[1, :, j], color=color, alpha=0.2)
    right.plot(widths, limit[:, j], color=color, lw=2, label=name)
    right.plot(WIDTH, c[1 + j], "o", color=color, ms=8)
right.axhline(0, color="0.6")
right.axvline(WIDTH, color="k", ls="--", lw=1)
right.set(title="line: infinite samples, band: repeated runs", xscale="log", xlabel="kernel width",
          ylabel="coefficient")
right.set_xticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
right.set_xticks([], minor=True)
right.legend()

print(f"black-box risk at the case   {f(*case):.0%}")
for j, name in enumerate(["temperature", "vibration"]):
    print(f"{name:<12} this run {c[1 + j]:+.2f}   limit {infinite_samples(WIDTH)[j]:+.2f}   "
          f"{REPEATS} runs from {at_width[:, j].min():+.2f} to {at_width[:, j].max():+.2f}")
print(f"local R2 {r2:.2f}, effective number of samples {effective:.0f} of {SAMPLES}")
plt.show()
