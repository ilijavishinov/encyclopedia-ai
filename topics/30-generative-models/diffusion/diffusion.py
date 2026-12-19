"""Diffusion model with an exact denoiser.

Destroys two shapes with Gaussian noise, then generates new points by running the
process backwards (DDPM or DDIM), optionally steered by classifier-free guidance.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SAMPLER = "ddpm"      # ddpm (stochastic) or ddim (deterministic)
STEPS = 60            # sampling steps (5 to 200)
CONDITION = "none"    # none, ring, cross
GUIDANCE = 1.0        # guidance scale w (0 to 6), used when a class is chosen
PARTICLES = 300
SEED = 2

T = 1000              # noise levels of the forward process
rng = np.random.default_rng(SEED)

# cosine schedule: share of the signal's variance left at noise level t (kept above 0)
t_all = np.arange(T + 1)
alpha_bar = np.cos((t_all / T + 0.008) / 1.008 * np.pi / 2) ** 2 / np.cos(0.008 / 1.008 * np.pi / 2) ** 2
alpha_bar = np.maximum(alpha_bar, 2e-4)

# training data: 70 points on a ring (class 0) and 70 on a cross (class 1)
a = np.arange(70) / 70 * 2 * np.pi
ring = [-0.55, 0.1] + 0.38 * np.c_[np.cos(a), np.sin(a)] + rng.normal(0, 0.01, (70, 2))
u = np.linspace(-0.4, 0.4, 35)
cross = np.r_[np.c_[0.6 + u, 0.1 + u], np.c_[0.6 + u, 0.1 - u]]
data, label = np.r_[ring, cross], np.repeat([0, 1], 70)


def expected_x0(x, t, points):
    """Best guess of the clean point: average of the training points, weighted by how well each explains x.

    A real model learns this with a network; for a small training set it can be computed exactly.
    """
    distance2 = ((x[:, None] - np.sqrt(alpha_bar[t]) * points[None]) ** 2).sum(2)
    log_w = -distance2 / (2 * max(1e-6, 1 - alpha_bar[t]))
    w = np.exp(log_w - log_w.max(1, keepdims=True))
    return w @ points / w.sum(1, keepdims=True)


def predict_noise(x, t):
    """The noise in x, with classifier-free guidance when a class is chosen."""
    signal, noise = np.sqrt(alpha_bar[t]), np.sqrt(max(1e-6, 1 - alpha_bar[t]))
    eps = (x - signal * expected_x0(x, t, data)) / noise
    if CONDITION != "none":
        chosen = data[label == ["ring", "cross"].index(CONDITION)]
        eps_c = (x - signal * expected_x0(x, t, chosen)) / noise
        eps = eps + GUIDANCE * (eps_c - eps)
    return eps


def sampler_step(x, t, t_next):
    """Remove part of the noise: from level t down to t_next."""
    now, after = alpha_bar[t], alpha_bar[t_next]
    x0 = (x - np.sqrt(1 - now) * predict_noise(x, t)) / np.sqrt(now)
    x0 = np.clip(x0, -2, 2)
    if SAMPLER == "ddim":        # keep the same noise, only less of it
        eps = (x - np.sqrt(now) * x0) / np.sqrt(1 - now)
        return np.sqrt(after) * x0 + np.sqrt(1 - after) * eps
    beta = 1 - now / after       # DDPM: mean of the posterior plus fresh noise
    mean = (np.sqrt(after) * beta * x0 + np.sqrt(now / after) * (1 - after) * x) / (1 - now)
    variance = (1 - after) / (1 - now) * beta if t_next > 0 else 0
    return mean + np.sqrt(variance) * rng.normal(size=x.shape)


# --- compute ------------------------------------------------------------
levels = [0, 250, 500, 1000]                     # snapshots of the forward process
noised = [np.sqrt(alpha_bar[t]) * data + np.sqrt(1 - alpha_bar[t]) * rng.normal(size=data.shape) for t in levels]

times = np.round(np.linspace(T, 0, STEPS + 1)).astype(int)
path = [rng.normal(size=(PARTICLES, 2))]         # start from pure noise
for t, t_next in zip(times, times[1:]):
    path.append(sampler_step(path[-1], t, t_next))
path = np.array(path)
stops = [0, round(0.5 * STEPS), round(0.75 * STEPS), STEPS]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 4, figsize=(12, 6.8), sharex=True, sharey=True, layout="constrained")
colors = np.where(label == 0, "C0", "C2")
for a, t, x in zip(ax[0], levels, noised):
    a.scatter(*x.T, s=9, c=colors)
    a.set_title(f"forward, t = {t}: {alpha_bar[t]:.0%} signal")
g = np.stack(np.meshgrid(np.arange(-1.5, 1.6, 0.3), np.arange(-1.2, 1.5, 0.3)), -1).reshape(-1, 2)
for a, i in zip(ax[1], stops):
    t = times[i]
    a.scatter(*data.T, s=6, c=colors, alpha=0.35)
    if i == STEPS:                               # the last part of the path of some particles
        a.plot(*np.moveaxis(path[-15:, :60], 2, 0), color="C1", lw=0.6, alpha=0.4)
    else:                                        # the score: which way is the data denser?
        score = -predict_noise(g, t) / np.sqrt(1 - alpha_bar[t])
        length = np.linalg.norm(score, axis=1, keepdims=True) + 1e-9
        a.quiver(*g.T, *(score / length * np.minimum(0.14, 0.03 * length)).T, angles="xy", scale_units="xy",
                 scale=1, width=0.005, color="0.6")
    a.scatter(*path[i].T, s=9, color="C1")
    a.set_title(f"generate, step {i} of {STEPS} (t = {t})")
for a in ax.flat:
    a.set(xlim=(-1.6, 1.6), ylim=(-1.3, 1.5), aspect="equal")
    a.grid(False)
fig.legend(handles=[plt.Line2D([], [], ls="", marker="o", color=c, label=name) for c, name in
                    [("C0", "ring (training)"), ("C2", "cross (training)"), ("C1", "generated particles")]]
           + [plt.Line2D([], [], color="0.6", label="score: direction of denser data")],
           loc="outside lower center", ncols=4)

final = path[-1]
distance = np.linalg.norm(final[:, None] - data[None], axis=2)
on_ring = label[distance.argmin(1)] == 0
print(f"{SAMPLER.upper()}, {STEPS} steps, condition: {CONDITION}" + (f", w = {GUIDANCE}" if CONDITION != "none" else ""))
for t in (250, 500, 750):
    print(f"t = {t}: signal share {alpha_bar[t]:.3f}, signal/noise {alpha_bar[t] / (1 - alpha_bar[t]):.3f}")
print(f"distance to nearest training point  {distance.min(1).mean():.3f} on average")
print(f"more than 0.05 away from all        {np.mean(distance.min(1) > 0.05):.0%}")
print(f"generated on ring / cross           {on_ring.mean():.0%} / {1 - on_ring.mean():.0%}")
if on_ring.any():
    print(f"of those on the ring, left half     {np.mean(final[on_ring, 0] < -0.55):.0%}")
plt.show()
