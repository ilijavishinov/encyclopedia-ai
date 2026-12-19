"""Consistency models: jump from noise straight to the end of the diffusion path.

Trains a table f(x, noise level) with the self-consistency rule on a 1-D toy
problem whose exact paths are known, then generates samples in one to four steps.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TRAINING = "distill"   # distill (a teacher gives the neighbour) or data (consistency training)
LEVELS = 40            # number of noise levels
SAMPLING_STEPS = 1     # 1 ... 4
SWEEPS = 0             # 0 = train until converged; e.g. 30 = stop early and see how far the answer has spread
SEED = 5

S_MIN, S_MAX, N = 0.01, 40.0, 3000
rng = np.random.default_rng(SEED)

# data: three Gaussians with mean 0 and variance 1; noisy point = data + sigma * noise
weight, center, width = np.array([0.30, 0.45, 0.25]), np.array([-1.6, 0.2, 1.7]), np.array([0.22, 0.30, 0.16])
mean = weight @ center
std = np.sqrt(weight @ (width**2 + (center - mean) ** 2))
center, width = (center - mean) / std, width / std

grid = np.linspace(-4, 4, 481)         # the table stores positions in units u = x / sqrt(1 + sigma^2)


def unit(sigma):
    return np.sqrt(1 + sigma**2)


def noise_levels(n):
    return (S_MIN ** (1 / 7) + np.linspace(0, 1, n + 1) * (S_MAX ** (1 / 7) - S_MIN ** (1 / 7))) ** 7


def posterior(x, sigma):
    """For a noisy x: probability of each peak, and mean of the clean point if it came from that peak."""
    v = width**2 + sigma**2
    log_p = np.log(weight) - 0.5 * np.log(v) - (x[..., None] - center) ** 2 / (2 * v)
    share = np.exp(log_p - log_p.max(-1, keepdims=True))
    return share / share.sum(-1, keepdims=True), center + width**2 / v * (x[..., None] - center)


def denoise(x, sigma):
    """The exact diffusion model: average of all clean points that could have produced x."""
    share, clean = posterior(x, sigma)
    return (share * clean).sum(-1)


def look_up(f, sigma, x):
    return np.interp(x / unit(sigma), grid, f)


def target(sigma_hi, sigma_lo, f_lo):
    """What the table should say at the noisier level: its own (frozen) answer one level lower."""
    x = grid * unit(sigma_hi)
    if TRAINING == "distill":          # neighbour = one DDIM step of the teacher along the path
        guess = denoise(x, sigma_hi)
        return look_up(f_lo, sigma_lo, guess + sigma_lo / sigma_hi * (x - guess))
    # consistency training: same clean point and same noise, but less of it; average over all clean points
    share, clean = posterior(x, sigma_hi)
    spread = width * sigma_hi / np.sqrt(width**2 + sigma_hi**2)
    z, w = np.polynomial.hermite_e.hermegauss(5)
    x0 = clean[..., None] + spread[:, None] * z
    answers = look_up(f_lo, sigma_lo, x0 + sigma_lo / sigma_hi * (x[:, None, None] - x0))
    return (share * (answers @ (w / w.sum()))).sum(-1)


def train():
    """f[n] = table at noise level n. f[0] is the anchor: at the lowest noise the answer is x itself."""
    anchor = grid * unit(S_MIN)
    if SWEEPS == 0:                    # fixed point of training: level 1 from level 0, level 2 from level 1, ...
        f = [anchor]
        for n in range(1, LEVELS + 1):
            f.append(target(sigma[n], sigma[n - 1], f[-1]))
        return np.array(f)
    f = np.array([anchor] + [0.3 * grid] * LEVELS)
    for _ in range(SWEEPS):            # every level moves a little towards the answer one level below
        new = [target(sigma[n], sigma[n - 1], f[n - 1]) for n in range(1, LEVELS + 1)]
        f[1:] += 0.35 * (np.array(new) - f[1:])
    return f


def consistency_samples(steps):
    x = look_up(f[-1], S_MAX, rng.normal(size=N) * unit(S_MAX))
    for tau in {1: [], 2: [0.8], 3: [1.5, 0.5], 4: [3, 1, 0.4]}[steps]:
        n = np.argmin(abs(np.log(sigma / tau)))
        if n > 0:                      # put noise back, jump again
            x = look_up(f[n], sigma[n], x + sigma[n] * rng.normal(size=N))
    return x


def follow_path(x, levels):
    """DDIM along the given noise levels; with many levels this is the exact path."""
    path = [x]
    for s, q in zip(levels, levels[1:]):
        guess = denoise(x, s)
        x = guess + q / s * (x - guess)
        path.append(x)
    return np.array(path)


def w1(x):
    peak = rng.choice(3, 200_000, p=weight)
    data = rng.normal(center[peak], width[peak])
    return np.mean(abs(np.sort(x) - np.quantile(data, (np.arange(N) + 0.5) / N)))


# --- compute ------------------------------------------------------------
sigma = noise_levels(LEVELS)
f = train()
samples = consistency_samples(SAMPLING_STEPS)
short = np.r_[noise_levels(max(1, SAMPLING_STEPS - 1))[::-1][:SAMPLING_STEPS], 0]
ddim = follow_path(rng.normal(size=N) * unit(S_MAX), short)[-1]
fine = noise_levels(400)[::-1]
paths = follow_path(np.linspace(-2.1, 2.1, 22) * unit(S_MAX), fine)
starts = np.linspace(-3, 3, 121)
exact = follow_path(starts * unit(S_MAX), fine)[-1]
between = np.mean(np.min(abs(samples[:, None] - center) / width, axis=1) > 3)

# --- draw ---------------------------------------------------------------
fig, (top, mid, low) = plt.subplots(3, 1, figsize=(9, 9), height_ratios=[1.5, 1, 1], layout="constrained")
shown = top.pcolormesh(sigma, grid, f.T, cmap="RdBu_r", vmin=-1.7, vmax=1.7, shading="nearest")
top.plot(fine, paths / unit(fine)[:, None], color="k", lw=0.8, alpha=0.6)
top.set(xscale="log", ylim=(-3, 3), xlabel="noise level σ", ylabel="x / √(1 + σ²)",
        title="colour = answer f(x, σ); lines = exact paths")
top.grid(False)
fig.colorbar(shown, ax=top)
mid.plot(starts, exact, color="0.75", lw=6, label="exact end of the path")
mid.plot(grid, f[-1], color="C0", lw=2, label="consistency model, one jump")
mid.plot(grid, denoise(grid * unit(S_MAX), S_MAX), "C1--", label="diffusion model, one step")
mid.set(xlim=(-3, 3), xlabel="starting noise", ylabel="answer")
mid.legend()
xs = np.linspace(-2.5, 2.5, 300)
density = (weight / width * np.exp(-((xs[:, None] - center) ** 2) / (2 * width**2))).sum(1) / np.sqrt(2 * np.pi)
low.hist(samples, 80, (-2.5, 2.5), density=True, color="C0", rwidth=0.9, label=f"samples, {SAMPLING_STEPS} step(s)")
low.plot(xs, density, color="C1", lw=2, label="data density")
low.set(xlabel="generated x", ylabel="density", ylim=(0, 1.6))
low.legend()

print(f"training: {TRAINING}, {LEVELS} noise levels, {SAMPLING_STEPS} sampling step(s)")
print(f"distance to the data (W1), consistency model  {w1(samples):.3f}")
print(f"distance to the data (W1), DDIM, same steps   {w1(ddim):.3f}")
print(f"samples between the peaks                     {between:.1%}")
plt.show()
