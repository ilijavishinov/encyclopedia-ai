"""Activation functions and how well gradients survive them.

Draws an activation function and its slope, and computes which share of a
layer's units would have almost no gradient for normally distributed inputs.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
ACTIVATION = "ReLU"       # any key of ACTIVATIONS
COMPARE_WITH = "GELU"     # any key of ACTIVATIONS, or None
MEAN = 0.0                # the inputs of the units (pre-activations) are N(MEAN, SPREAD²)
SPREAD = 1.0
NEAR_ZERO = 0.05          # a unit with a smaller slope than this counts as (nearly) dead


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


ACTIVATIONS = {           # name: (function, derivative)
    "sigmoid": (sigmoid, lambda x: sigmoid(x) * (1 - sigmoid(x))),
    "tanh": (np.tanh, lambda x: 1 - np.tanh(x)**2),
    "ReLU": (lambda x: np.maximum(0, x), lambda x: (x > 0).astype(float)),
    "Leaky ReLU": (lambda x: np.where(x > 0, x, 0.05 * x), lambda x: np.where(x > 0, 1, 0.05)),
    "ELU": (lambda x: np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1), lambda x: np.exp(np.minimum(x, 0))),
    "GELU": (lambda x: x * norm.cdf(x), lambda x: norm.cdf(x) + x * norm.pdf(x)),
    "SiLU": (lambda x: x * sigmoid(x), lambda x: sigmoid(x) * (1 + x * (1 - sigmoid(x)))),
    "Softplus": (lambda x: np.logaddexp(0, x), sigmoid),
}


def gradient_health(slope):
    """Share of units with a slope near zero, and the mean slope, for inputs N(MEAN, SPREAD²)."""
    x = np.linspace(MEAN - 4 * SPREAD, MEAN + 4 * SPREAD, 20001)
    weight = norm.pdf(x, MEAN, SPREAD)
    weight /= weight.sum()
    s = abs(slope(x))
    return weight[s < NEAR_ZERO].sum(), weight @ s


# --- draw ---------------------------------------------------------------
fig, (ax_f, ax_d, ax_h) = plt.subplots(3, 1, figsize=(8, 9), height_ratios=[1.4, 1, 1], layout="constrained")
x = np.linspace(-5, 5, 1001)
for name, style in [(COMPARE_WITH, "C1--"), (ACTIVATION, "C0-")]:
    if name:
        f, slope = ACTIVATIONS[name]
        ax_f.plot(x, f(x), style, lw=2, label=name)
        ax_d.plot(x, slope(x), style, lw=2, label=name)
ax_f.set(title="activation f(x)", ylim=(-1.5, 3))
ax_f.legend(loc="upper left")
ax_d.axhspan(-NEAR_ZERO, NEAR_ZERO, color="C7", alpha=0.2, label=f"|slope| < {NEAR_ZERO}")
ax_d.set(title="derivative f′(x): every gradient is multiplied by this", xlabel="x", ylim=(-0.2, 1.2))
ax_d.legend(loc="upper left")

slope = ACTIVATIONS[ACTIVATION][1]
x = np.linspace(min(-5, MEAN - 4 * SPREAD), max(5, MEAN + 4 * SPREAD), 2001)
density = norm.pdf(x, MEAN, SPREAD)
ax_h.plot(x, density, color="C3", lw=2, label=f"inputs of the units: N({MEAN:g}, {SPREAD:g}²)")
ax_h.fill_between(x, density, where=abs(slope(x)) < NEAR_ZERO, color="C7", alpha=0.35,
                  label=f"units with |f′| < {NEAR_ZERO} for {ACTIVATION}")
ax_h.set(xlabel="pre-activation x", ylabel="density", xlim=(x[0], x[-1]), ylim=(0, density.max() * 1.35))
ax_h.legend(loc="upper left", ncols=2)

print(f"inputs of the units: N({MEAN:g}, {SPREAD:g}²)")
print(f"{'':<12}{'f(0)':>7}{'f′(0)':>8}{'near-zero slope':>17}{'mean |f′|':>11}{'after 10 layers':>17}")
for name, (f, slope) in ACTIVATIONS.items():
    dead, mean_slope = gradient_health(slope)
    print(f"{name:<12}{f(np.zeros(1))[0]:>7.3f}{slope(np.zeros(1))[0]:>8.3f}"
          f"{dead:>17.1%}{mean_slope:>11.3f}{mean_slope**10:>17.2g}")
plt.show()
