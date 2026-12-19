"""Transformations of random variables: where does the probability go?

Pushes a known input density through y = g(x) with the change-of-variables formula, follows one
thin strip of probability, and checks the result against transformed random samples.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit, logit, ndtr, ndtri

# --- knobs (same as on the page) ---------------------------------------
TRANSFORM = "sigmoid"  # linear, exp, square, sigmoid, Phi, inverse exponential, tan
A = 1.0                # parameter a inside the transformation
X0 = 0.62              # left edge of the strip, as a fraction of the input range
DX = 0.04              # width of the strip, as a fraction of the input range
SAMPLES = 20000
SEED = 11


def normal_pdf(x):
    return np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)


def uniform_pdf(u):
    return np.where((u > 0) & (u < 1), 1.0, 0.0)


# name: (input, g(x), slope g'(x), [every inverse branch x(y)], range of y to plot)
TRANSFORMS = {
    "linear": ("normal", lambda x: A * x + 1, lambda x: A + 0 * x,
               [lambda y: (y - 1) / A], (1 - 3.6 * A, 1 + 3.6 * A)),
    "exp": ("normal", lambda x: np.exp(A * x), lambda x: A * np.exp(A * x),
            [lambda y: np.log(y) / A], (0, min(30, np.exp(2.2 * A)))),
    "square": ("normal", lambda x: x**2, lambda x: 2 * x,
               [lambda y: np.sqrt(y), lambda y: -np.sqrt(y)], (0, 6)),
    "sigmoid": ("normal", lambda x: expit(A * x), lambda x: A * expit(A * x) * expit(-A * x),
                [lambda y: logit(y) / A], (0, 1)),
    "Phi": ("normal", lambda x: ndtr(A * x), lambda x: A * normal_pdf(A * x),
            [lambda y: ndtri(y) / A], (0, 1)),
    "inverse exponential": ("uniform", lambda u: -np.log(1 - u) / A, lambda u: 1 / (A * (1 - u)),
                            [lambda y: 1 - np.exp(-A * y)], (0, 5 / A)),
    "tan": ("uniform", lambda u: A * np.tan(np.pi * (u - 0.5)),
            lambda u: A * np.pi / np.cos(np.pi * (u - 0.5))**2,
            [lambda y: np.arctan(y / A) / np.pi + 0.5], (-8, 8)),
}
kind, g, slope, branches, (y_low, y_high) = TRANSFORMS[TRANSFORM]
input_pdf = normal_pdf if kind == "normal" else uniform_pdf
x_low, x_high = (-3.5, 3.5) if kind == "normal" else (0, 1)


def output_pdf(y):
    """Change of variables: input density divided by the stretch |g'|, added over all x with g(x) = y."""
    return sum(input_pdf(x) / abs(slope(x)) for x in (inverse(y) for inverse in branches))


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
samples = g(rng.normal(size=SAMPLES) if kind == "normal" else rng.random(SAMPLES))
counts, edges = np.histogram(samples, bins=60, range=(y_low, y_high))
histogram = counts / (SAMPLES * (edges[1] - edges[0]))

y = np.linspace(y_low, y_high, 602)[1:-1]    # without the end points, where the formula can be infinite
density = output_pdf(y)
top = min(density.max(), 1.3 * histogram.max())

left = x_low + X0 * (x_high - x_low)
right = min(x_high - 1e-6, left + DX * (x_high - x_low))
middle = (left + right) / 2
strips = [(left, right, "C3")]
strip_y = sorted([g(left), g(right)])
if TRANSFORM == "square":
    if left < 0 < right:                     # the strip contains the turning point of x²
        reach = max(-left, right)
        strips, strip_y = [(-reach, reach, "C3")], [0, reach**2]
    else:                                    # -x lands on the same y as x
        strips.append((-right, -left, "C4"))
cdf = ndtr if kind == "normal" else np.asarray
probability = sum(cdf(b) - cdf(a) for a, b, _ in strips)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["out", "curve"], [".", "in"], ["hist", "hist"]], figsize=(8.5, 9.5),
                             width_ratios=[1, 2.6], height_ratios=[2.2, 0.9, 1.3], layout="constrained")
x = np.linspace(x_low, x_high, 402)[1:-1]
ax["curve"].plot(x, g(x), "k", lw=2.2, label="y = g(x)")
ax["in"].plot(x, input_pdf(x), "C0")
ax["in"].fill_between(x, input_pdf(x), color="C0", alpha=0.2)
ax["out"].plot(np.minimum(density, top), y, "C1")
ax["out"].fill_betweenx(y, np.minimum(density, top), color="C1", alpha=0.2)

for a, b, color in strips:
    ax["in"].fill_between([a, b], [input_pdf(a), input_pdf(b)], color=color, alpha=0.8)
    ax["curve"].axvspan(a, b, color=color, alpha=0.35)
visible = np.clip(strip_y, y_low, y_high)
inside = np.linspace(*visible, 52)[1:-1]
ax["out"].fill_betweenx(inside, np.minimum(output_pdf(inside), top), color="C3", alpha=0.8)
ax["curve"].axhspan(*visible, color="C3", alpha=0.35, label="a strip and its image")
ax["curve"].set(xlim=(x_low, x_high), ylim=(y_low, y_high), title=f"{kind} input, '{TRANSFORM}', a = {A}")
ax["curve"].legend()
ax["in"].set(xlim=(x_low, x_high), ylim=(0, None), xlabel="input x", ylabel="density of X")
ax["out"].set(xlim=(1.08 * top, 0), ylim=(y_low, y_high), xlabel="density of Y", ylabel="output y")

ax["hist"].stairs(histogram, edges, fill=True, color="0.8", label=f"histogram of g(X), {SAMPLES} samples")
ax["hist"].plot(y, density, "C1", lw=2.2, label="change-of-variables formula")
ax["hist"].set(xlim=(y_low, y_high), ylim=(0, 1.12 * max(top, histogram.max())))
ax["hist"].set(xlabel="y", ylabel="density of Y")
ax["hist"].legend()

y0 = g(middle)
print(f"x0 = {middle:.3f}  ->  y0 = g(x0) = {y0:.3f}")
print(f"input density f_X(x0)      {input_pdf(middle):.4g}")
print(f"stretch |g'(x0)|           {abs(slope(middle)):.4g}")
print(f"f_X(x0) / |g'(x0)|         {input_pdf(middle) / abs(slope(middle)):.4g}")
print(f"output density f_Y(y0)     {output_pdf(y0):.4g}   (x values that land on y0: {len(branches)})")
print(f"probability in the strip   {probability:.4f}")
print(f"share of samples there     {((samples > strip_y[0]) & (samples < strip_y[1])).mean():.4f}")
plt.show()
