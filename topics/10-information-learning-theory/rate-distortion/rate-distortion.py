"""Rate-distortion theory: the price of lossy compression.

Computes the best possible trade-off between bits and error with the
Blahut-Arimoto algorithm and compares it with ordinary rounding to a few levels.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import laplace, norm, uniform

# --- knobs (same as on the page) ---------------------------------------
SOURCE = "gaussian"     # gaussian, laplace, uniform, clusters (all with mean 0 and variance 1)
DISTORTION = "squared"  # squared, absolute
BETA = 3.16             # price of distortion for the lower plot
LEVELS = 4              # levels of the scalar quantizer shown in the lower plot
GRID = 141

CENTRE = 0.92           # cluster positions; their width is chosen so that the total variance is 1
WIDTH = np.sqrt(1 - CENTRE**2)
SOURCES = {             # name: (density, half-width of the grid)
    "gaussian": (norm.pdf, 4.2),
    "laplace": (laplace(scale=np.sqrt(0.5)).pdf, 7),
    "uniform": (uniform(-np.sqrt(3), 2 * np.sqrt(3)).pdf, np.sqrt(3)),
    "clusters": (lambda x: (norm.pdf(x, -CENTRE, WIDTH) + norm.pdf(x, CENTRE, WIDTH)) / 2, 3.2),
}


def error(x, y):
    return (x - y) ** 2 if DISTORTION == "squared" else abs(x - y)


def blahut_arimoto(p, d, beta, steps):
    """Best map p(y|x) at price beta. Returns (map, use of each y, distortion, rate in bits)."""
    r = np.full(len(p), 1 / len(p))            # how often each reconstruction value is used
    closeness = np.exp(-beta * d)
    for _ in range(steps):
        channel = r * closeness                # prefer values that are close AND popular
        channel /= channel.sum(1, keepdims=True)
        r = p @ channel                        # recount the popularity
    ratio = np.where(channel > 1e-14, channel / np.maximum(r, 1e-300), 1)
    return channel, r, np.sum(p[:, None] * channel * d), np.sum(p[:, None] * channel * np.log2(ratio))


def lloyd_max(density, k, steps=400):
    """Best k-level quantizer: alternate nearest-level cells and their best centres (1-D k-means)."""
    x = np.linspace(-9, 9, 4201)
    w = density(x) / density(x).sum()
    cdf = np.cumsum(w)
    levels = x[np.searchsorted(cdf, (np.arange(k) + 0.5) / k)]
    for _ in range(steps):
        cell = np.searchsorted((levels[1:] + levels[:-1]) / 2, x)
        mass = np.bincount(cell, w, k)
        if DISTORTION == "squared":            # the mean minimises squared error, the median absolute error
            levels = np.bincount(cell, w * x, k) / mass
        else:
            levels = x[np.searchsorted(cdf, np.cumsum(mass) - mass / 2)]
    return levels, w @ error(x, levels[cell]), -(mass * np.log2(mass)).sum()


# --- compute ------------------------------------------------------------
density, reach = SOURCES[SOURCE]
x = -reach + (np.arange(GRID) + 0.5) * 2 * reach / GRID
p = density(x) / density(x).sum()
d = error(x[:, None], x)
curve = np.array([blahut_arimoto(p, d, beta, 150)[2:] for beta in 10 ** np.arange(-0.4, 1.85, 0.08)])
curve = np.vstack([[p @ error(x, 0), 0], curve[curve[:, 1] > 0.002]])
channel, use, D, R = blahut_arimoto(p, d, BETA, 400)
quantizers = [lloyd_max(density, k) for k in range(1, 11)]
levels, Dq, Rq = quantizers[LEVELS - 1]
ideal = np.interp(Dq, curve[::-1, 0], curve[::-1, 1])

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 9), layout="constrained")
top.fill_between(curve[:, 0], curve[:, 1], color="C7", alpha=0.1)
top.plot(*curve.T, "C0", lw=2.5, label="R(D): the best possible")
if DISTORTION == "squared":
    grid = np.linspace(0.005, 1, 300)
    top.plot(grid, 0.5 * np.log2(1 / grid), "0.5", ls="--", label="R(D) of a Gaussian with equal variance")
top.plot([q[1] for q in quantizers], [q[2] for q in quantizers], "C1o",
         label="1-10 level quantizer + ideal entropy coder")
top.plot(D, R, "C0o", ms=9)
top.plot(Dq, Rq, "o", ms=14, mfc="none", mec="C1")
top.text(0.02, 0.06, "impossible", color="0.4", transform=top.transAxes)
top.set(title=f"{SOURCE} source, {DISTORTION} error", xlabel="distortion D",
        ylabel="rate R (bits per sample)", ylim=(0, 3.6))
top.legend()

show = min(reach, 3.6)
bottom.pcolormesh(x, x, (channel / channel.max(1, keepdims=True)).T, cmap="Blues", shading="nearest")
bottom.grid(False)
fine = np.linspace(-show, show, 2000)
bottom.plot(fine, levels[np.searchsorted((levels[1:] + levels[:-1]) / 2, fine)], "C1", lw=2,
            label=f"{LEVELS}-level quantizer")
bottom.fill_betweenx(x, -show, -show + 0.9 * use / use.max(), color="C2", label="how often each x̂ is used")
bottom.set(title=f"ideal map p(x̂ | x) at β = {BETA}: D = {D:.3f}, R = {R:.2f} bits", xlabel="original x",
           ylabel="reconstruction x̂", xlim=(-show, show), ylim=(-min(show, 2.7), min(show, 2.7)))
bottom.legend(loc="lower right")

print(f"ideal code at beta = {BETA}   D = {D:.4f}, R = {R:.3f} bits")
print(f"{LEVELS}-level quantizer          D = {Dq:.4f}, rate = {Rq:.3f} bits")
print(f"R(D) at that distortion    {ideal:.3f} bits, so the quantizer wastes {Rq - ideal:.3f}")
plt.show()
