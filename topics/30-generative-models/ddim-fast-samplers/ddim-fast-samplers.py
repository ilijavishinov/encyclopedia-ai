"""DDIM and fast diffusion samplers.

Follows the path from noise to data with four samplers that share the same exact
denoiser, and measures how quickly their error falls with the number of network calls.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SAMPLER = "ddim"    # ddpm, ddim, heun, dpm (= DPM-Solver++ 2M)
NFE = 12            # network calls
SPACING = "karras"  # karras, time, log
DATA = "spiral"     # spiral, ring, cross
SEED = 1

S_MAX, S_MIN = 157.0, 0.01   # largest and smallest noise level of the DDPM schedule
NAMES = {"ddpm": "DDPM", "ddim": "DDIM", "heun": "Heun", "dpm": "DPM-Solver++ 2M"}
COLORS = {"ddpm": "C4", "ddim": "C1", "heun": "C2", "dpm": "C0"}


def make_blobs():
    """Centres and common width of the Gaussian blobs that define the data."""
    if DATA == "ring":
        a = np.arange(8) * np.pi / 4
        return 1.3 * np.c_[np.cos(a), np.sin(a)], 0.12
    if DATA == "spiral":
        a = 0.9 + 0.24 * np.arange(40)
        return 0.18 * a[:, None] * np.c_[np.cos(a), np.sin(a)], 0.07
    u = np.linspace(-1.5, 1.5, 11)
    return np.r_[np.c_[u, u], np.c_[u, -u]], 0.07


centers, width = make_blobs()


def denoise(x, sigma):
    """Exact E[clean point | noisy point x]: the answer a perfect network would give."""
    v = width**2 + sigma**2
    d2 = ((x[:, None] - centers) ** 2).sum(-1)
    share = np.exp((d2.min(1, keepdims=True) - d2) / (2 * v))
    share /= share.sum(1, keepdims=True)
    return (width**2 * x + sigma**2 * share @ centers) / v


def noise_levels(n, spacing):
    u = np.linspace(0, 1, n)
    if spacing == "karras":
        levels = (S_MAX ** (1 / 7) + u * (S_MIN ** (1 / 7) - S_MAX ** (1 / 7))) ** 7
    elif spacing == "log":
        levels = S_MAX * (S_MIN / S_MAX) ** u
    else:                     # evenly spaced training times 1000 ... 1 of the DDPM schedule
        signal = np.cumprod(1 - np.linspace(1e-4, 0.02, 1000))
        levels = np.exp(np.interp(1000 - u * 999, np.arange(1, 1001), np.log(np.sqrt((1 - signal) / signal))))
    return np.r_[levels, 0.0]


def sample(sampler, nfe, start, spacing="karras", rng=None):
    """Returns the points after every step, as an array (steps + 1, points, 2)."""
    levels = noise_levels((nfe + 1) // 2 if sampler == "heun" else nfe, spacing)
    x = start * S_MAX
    path, before, h_before = [x], None, None
    for s, q in zip(levels, levels[1:]):              # from noise level s to the lower level q
        guess = denoise(x, s)
        h = np.log(s / q) if q > 0 else np.inf
        if sampler == "ddpm":                         # overshoot to a lower level, then add fresh noise
            fresh = q * np.sqrt(1 - (q / s) ** 2)
            x = guess + q**2 / s**2 * (x - guess) + fresh * rng.normal(size=x.shape)
        elif sampler == "heun" and q > 0:             # look ahead, then use the average direction
            slope = (x - guess) / s
            ahead = x + (q - s) * slope
            x = x + (q - s) * (slope + (ahead - denoise(ahead, q)) / q) / 2
        elif sampler == "dpm" and before is not None and q > 0:   # extrapolate the guess
            r = h_before / h
            better = (1 + 1 / (2 * r)) * guess - before / (2 * r)
            x = q / s * x + (1 - q / s) * better
        else:                                         # DDIM: straight towards the guess
            x = guess + q / s * (x - guess)
        before, h_before = guess, h
        path.append(x)
    return np.array(path), levels


def distance_to_data(points, rng):
    """Average 1-D Wasserstein distance over 8 viewing directions."""
    truth = centers[rng.integers(len(centers), size=20_000)] + width * rng.normal(size=(20_000, 2))
    a = np.arange(8) * np.pi / 8
    view = np.array([np.cos(a), np.sin(a)])
    q = (np.arange(len(points)) + 0.5) / len(points)
    return np.mean(abs(np.sort(points @ view, axis=0) - np.quantile(truth @ view, q, axis=0)))


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
start = rng.normal(size=(600, 2))
path, levels = sample(SAMPLER, NFE, start, SPACING, rng)
samples, exact = path[-1], sample("heun", 799, start)[0][-1]
misses = np.mean(np.sqrt(((samples[:, None] - centers) ** 2).sum(-1).min(1)) > 3.5 * width)

budgets = [3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96]
few = start[:120]
error = {m: [np.median(np.hypot(*(sample(m, n, few, SPACING)[0][-1] - exact[:120]).T)) for n in budgets]
         for m in ["ddim", "heun", "dpm"]}
order = {m: -np.polyfit(np.log(budgets[5:10]), np.log(e[5:10]), 1)[0] for m, e in error.items()}

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 7), layout="constrained")
ax = fig.subplot_mosaic([["paths", "error"], ["levels", "levels"]], height_ratios=[4, 1])
shown = path / np.sqrt(1 + levels**2)[:, None, None]          # rescaled so that the noise has unit size
ax["paths"].plot(shown[:, :24, 0], shown[:, :24, 1], "-", color=COLORS[SAMPLER], lw=1, alpha=0.7)
ax["paths"].scatter(*samples.T, s=6, color=COLORS[SAMPLER], alpha=0.5, label=f"{NAMES[SAMPLER]}, {NFE} calls")
if SAMPLER != "ddpm":
    ax["paths"].scatter(*exact[:24].T, marker="x", s=26, color="k", lw=1, zorder=3, label="exact end points")
ax["paths"].set(title="24 paths and 600 samples", xlim=(-2.6, 2.6), ylim=(-2.6, 2.6), aspect="equal")
ax["paths"].legend(loc="upper right")

for m, e in error.items():
    ax["error"].loglog(budgets, e, "o-", ms=4, color=COLORS[m], label=f"{NAMES[m]} (order {order[m]:.1f})")
ax["error"].axvline(NFE, color="k", ls=":")
ax["error"].set(title="median distance to the exact end point", xlabel="network calls (NFE)", ylim=(1e-4, 5))
ax["error"].legend(loc="lower left")

for i, g in enumerate(["log", "time", "karras"]):
    ax["levels"].plot(noise_levels(len(levels) - 1, g)[:-1], [i] * (len(levels) - 1), "o", ms=5,
                      color=COLORS[SAMPLER] if g == SPACING else "0.7")
ax["levels"].set(xscale="log", yticks=[0, 1, 2], yticklabels=["even in log σ", "even in time", "Karras"],
                 ylim=(-0.5, 2.5), xlabel="noise level σ of each step")

print(f"{NAMES[SAMPLER]}, {NFE} network calls, {len(levels) - 1} steps, spacing {SPACING}, data {DATA}")
print(f"distance of samples to the data      {distance_to_data(samples, rng):.3f}")
print(f"samples that miss the data           {misses:.1%}")
if SAMPLER != "ddpm":
    print(f"median distance to exact end point   {np.median(np.hypot(*(samples - exact).T)):.4f}")
print("measured order (NFE 16 to 64)        " + ", ".join(f"{NAMES[m]} {o:.2f}" for m, o in order.items()))
plt.show()
