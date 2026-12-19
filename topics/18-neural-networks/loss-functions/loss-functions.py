"""Loss functions: how the choice of a loss changes the fit.

Fits a line with squared, Huber and absolute error to data with a few outliers,
then draws the usual regression and classification losses next to their slopes.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
N_OUTLIERS = 4         # 0 to 10
HUBER_DELTA = 0.15     # residuals beyond this size pull with constant force (0.02 to 1.5)
FOCAL_GAMMA = 2.0      # 0 = plain cross-entropy
N_POINTS = 30
SEED = 1


def fit_line(x, y, weight_of, rounds):
    """Iteratively reweighted least squares.

    A loss with slope g(r) pulls like a squared error that has the weight g(r) / r,
    so: fit, compute the weights from the residuals, fit again, ...
    """
    A = np.c_[np.ones_like(x), x]
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    for _ in range(rounds):
        w = weight_of(y - A @ coef)
        coef = np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * y))
    return coef                                  # intercept, slope


def huber_weight(r):
    return HUBER_DELTA / np.maximum(np.abs(r), HUBER_DELTA)


def absolute_weight(r):
    return 1 / np.maximum(np.abs(r), 1e-4)


def huber(r):
    return np.where(abs(r) <= HUBER_DELTA, r**2 / 2, HUBER_DELTA * (abs(r) - HUBER_DELTA / 2))


def sigmoid(m):
    return 1 / (1 + np.exp(-m))


def cross_entropy(m):
    return np.log2(1 + np.exp(-m))               # in bits, as a function of the margin m


def focal(m):
    return (1 - sigmoid(m))**FOCAL_GAMMA * cross_entropy(m)


# --- fit the same data three times ---------------------------------------
rng = np.random.default_rng(SEED)
x = rng.uniform(0, 1, N_POINTS)
y = 0.3 + 0.5 * x + rng.normal(0, 0.06, N_POINTS)
x_out = 0.85 + 0.016 * np.arange(10)[:N_OUTLIERS]
y_out = (1.75 + rng.normal(0, 0.08, 10))[:N_OUTLIERS]
x_all, y_all = np.r_[x, x_out], np.r_[y, y_out]
fits = {
    "squared error": fit_line(x_all, y_all, None, 0),
    f"Huber, δ = {HUBER_DELTA}": fit_line(x_all, y_all, huber_weight, 80),
    "absolute error": fit_line(x_all, y_all, absolute_weight, 200),
}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["fit", "fit"], ["reg", "cls"], ["reg slope", "cls slope"]], figsize=(9, 10),
                             height_ratios=[1.4, 1, 1], layout="constrained")
ends = np.array([0, 1])
ax["fit"].scatter(x, y, s=16, color="0.5", label="data")
ax["fit"].scatter(x_out, y_out, s=28, color="C7", label="outliers")
ax["fit"].plot(ends, 0.3 + 0.5 * ends, ":", color="k", label="true line")
for (name, (a, b)), color, style in zip(fits.items(), ["C1", "C0", "C2"], ["-", "-", "--"]):
    ax["fit"].plot(ends, a + b * ends, style, color=color, lw=2.2, label=f"{name}: slope {b:.2f}")
ax["fit"].set(title="one data set, three losses", xlabel="x", ylabel="y", ylim=(0, 2.1))
ax["fit"].legend(loc="upper left")

r = np.linspace(-2, 2, 401)
for name, loss, slope, color in [("r² / 2", r**2 / 2, r, "C1"),
                                 ("Huber", huber(r), np.clip(r, -HUBER_DELTA, HUBER_DELTA), "C0"),
                                 ("|r|", abs(r), np.sign(r), "C2")]:
    ax["reg"].plot(r, loss, color=color, label=name)
    ax["reg slope"].plot(r, slope, color=color, label=name)
ax["reg"].set(title="regression losses", ylabel="loss")
ax["reg slope"].set(title="their slopes: how hard a point pulls", xlabel="residual r")

m = np.linspace(-3, 3, 601)
ax["cls"].plot(m, m < 0, color="0.5", label="0-1 loss")
for name, loss, color in [("hinge", np.maximum(0, 1 - m), "C3"), ("cross-entropy", cross_entropy(m), "C0"),
                          (f"focal, γ = {FOCAL_GAMMA:g}", focal(m), "C4")]:
    style = "--" if name.startswith("focal") else "-"
    ax["cls"].plot(m, loss, style, color=color, label=name)
    ax["cls slope"].plot(m, -np.gradient(loss, m), style, color=color, label=name)
ax["cls"].set(title="classification losses (in bits)", ylim=(-0.1, 4))
ax["cls slope"].set(title="their push toward a larger margin", xlabel="margin m = y·f(x)  (right if > 0)")
for key in ["reg", "cls"]:
    ax[key].legend()

print(f"{'true slope':<28}0.50")
for name, (a, b) in fits.items():
    print(f"{'slope, ' + name:<28}{b:.2f}")
for p in (0.9, 0.1):
    print(f"focal / cross-entropy at p = {p}:  {(1 - p)**FOCAL_GAMMA:.0%}")
print(f"cross-entropy at margin 2:  {cross_entropy(2):.3f} bits,  hinge: {max(0, 1 - 2)}")
plt.show()
