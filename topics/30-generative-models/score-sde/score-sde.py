"""Score matching and the SDE view of diffusion.

Uses the exact score of a noisy three-Gaussian mixture to turn noise into data,
with any amount of fresh noise on the way back (ODE or reverse SDE), and shows
that averaged denoising targets equal the score.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PROCESS = "vp"     # vp (DDPM), ve (NCSN), sub (sub-VP)
LAM = 1.0          # fresh noise on the way back: 0 = probability-flow ODE, 1 = reverse SDE
STEPS = 100
START = "ok"       # ok = correct Gaussian noise, bad = all noise on one side
T_LOOK = 0.1       # time shown in the score plot
PARTICLES = 1500
SEED = 1

T_END = 1e-3       # stop just before t = 0, where the score of sharp peaks is huge
rng = np.random.default_rng(SEED)

# data: three Gaussians, shifted and scaled to mean 0 and variance 1
weight = np.array([0.30, 0.45, 0.25])
center = np.array([-1.6, 0.2, 1.7])
width = np.array([0.22, 0.30, 0.16])
mean = weight @ center
std = np.sqrt(weight @ (width**2 + (center - mean) ** 2))
center, width = (center - mean) / std, width / std


def beta(t):
    return 0.1 + 19.9 * t


def process(t):
    """Signal scale a, noise level sigma, drift factor f (drift = f * x) and g^2 at time t."""
    a = np.exp(-0.25 * t**2 * 19.9 - 0.05 * t)
    if PROCESS == "vp":
        return a, np.sqrt(1 - a**2), -0.5 * beta(t), beta(t)
    if PROCESS == "sub":
        return a, 1 - a**2, -0.5 * beta(t), beta(t) * (1 - a**4)
    sigma = 0.01 * 1000**t                            # variance exploding: 0.01 ... 10
    return 1.0, sigma, 0.0, 2 * np.log(1000) * sigma**2


def parts(x, t):
    """Weighted density of each noisy mixture component at x, plus component means and variances."""
    a, sigma, _, _ = process(t)
    m, v = a * center, a**2 * width**2 + sigma**2
    log_p = np.log(weight) - 0.5 * np.log(2 * np.pi * v) - (x[..., None] - m) ** 2 / (2 * v)
    return log_p, m, v


def log_density(x, t):
    return np.logaddexp.reduce(parts(x, t)[0], axis=-1)


def score(x, t):
    log_p, m, v = parts(x, t)
    share = np.exp(log_p - log_p.max(-1, keepdims=True))
    share /= share.sum(-1, keepdims=True)             # which component does x belong to?
    return (share * (m - x[..., None]) / v).sum(-1)


def spread(t):
    a, sigma, _, _ = process(t)
    return np.sqrt(a**2 + sigma**2)                   # the data have variance 1


def draw_data(n):
    k = rng.choice(3, n, p=weight)
    return rng.normal(center[k], width[k])


def generate():
    """Euler-Maruyama from t = 1 (noise) down to T_END (data)."""
    x = rng.normal(size=PARTICLES) * spread(1)
    if START == "bad":
        x = spread(1) * (0.9 + 0.25 * rng.normal(size=PARTICLES))
    dt, path = (1 - T_END) / STEPS, [x]
    for i in range(STEPS):
        t = 1 - i * dt
        _, _, f, g2 = process(t)
        drift = f * x - 0.5 * (1 + LAM**2) * g2 * score(x, t)
        x = x - drift * dt + LAM * np.sqrt(g2 * dt) * rng.normal(size=PARTICLES)
        path.append(x)
    return np.linspace(1, T_END, STEPS + 1), np.array(path)


def ode_log_likelihood(x, n=300):
    """Push data to noise along the ODE and add up how much the flow stretches space."""
    def velocity(x, t):
        _, _, f, g2 = process(t)
        return f * x - 0.5 * g2 * score(x, t)

    def stretch(x, t):
        return (velocity(x + 1e-4, t) - velocity(x - 1e-4, t)) / 2e-4

    dt, total = (1 - T_END) / n, np.zeros(len(x))
    for t in T_END + dt * np.arange(n):               # Heun's method
        k1 = velocity(x, t)
        x2 = x + dt * k1
        k2 = velocity(x2, t + dt)
        total += dt / 2 * (stretch(x, t) + stretch(x2, t + dt))
        x = x + dt / 2 * (k1 + k2)
    return total - 0.5 * np.log(2 * np.pi * spread(1) ** 2) - x**2 / (2 * spread(1) ** 2)


# --- compute ------------------------------------------------------------
times, path = generate()
reference = np.quantile(draw_data(200_000), (np.arange(PARTICLES) + 0.5) / PARTICLES)
w1 = np.mean(abs(np.sort(path[-1]) - reference))      # 1-D Wasserstein distance

a, sigma, _, _ = process(T_LOOK)
eps = rng.normal(size=20_000)
noisy = a * draw_data(20_000) + sigma * eps
bins = np.linspace(-3.2, 3.2, 27)
which = np.digitize(noisy / spread(T_LOOK), bins)

# --- draw ---------------------------------------------------------------
fig, (top, mid, low) = plt.subplots(3, 1, figsize=(9, 9), height_ratios=[1.5, 1, 1.2], layout="constrained")
u, ts = np.linspace(-3.2, 3.2, 200), np.linspace(T_END, 1, 200)
density = np.array([np.exp(log_density(u * spread(t), t)) for t in ts])
density /= density.max(1, keepdims=True)
top.imshow(density.T, origin="lower", extent=(0, 1, -3.2, 3.2), aspect="auto", alpha=0.75)
top.plot(times, path[:, :26] / spread(times)[:, None], color="C1", lw=0.9, alpha=0.8)
top.axvline(T_LOOK, color="k", ls=":")
top.set(title="from noise (right) to data (left); blue = exact density", xlabel="time t", ylabel="x / spread",
        ylim=(-3.2, 3.2))
top.grid(False)

mid.hist(path[-1], 64, (-3.2, 3.2), density=True, color="C1", rwidth=0.9, label=f"{PARTICLES} generated points")
mid.plot(u, np.exp(log_density(u, T_END)), color="C0", lw=2, label="exact density")
mid.set(xlabel="x at t = 0", ylabel="density")
mid.legend()

low.scatter(noisy[:450] / spread(T_LOOK), -eps[:450], s=8, color="0.6", label="one training target (-ε)")
low.plot(u, sigma * score(u * spread(T_LOOK), T_LOOK), color="C0", lw=2.2, label="exact score × σ")
for b in range(1, len(bins)):
    if np.sum(which == b) > 30:
        low.plot((bins[b - 1] + bins[b]) / 2, -eps[which == b].mean(), "o", color="C1")
low.plot([], [], "o", color="C1", label="average target nearby")
low.set(title=f"denoising score matching at t = {T_LOOK}", xlabel="noisy point / spread", ylabel="score × σ")
low.legend(loc="upper right")

points = draw_data(300)
print(f"process {PROCESS}, λ = {LAM}, {STEPS} steps, start: {START}")
print(f"distance to the data (W1)         {w1:.3f}")
print(f"signal scale / noise at t = {T_LOOK}   {a:.3f} / {sigma:.3f}")
print(f"log-likelihood of data, via ODE   {ode_log_likelihood(points).mean():.3f}")
print(f"log-likelihood of data, exact     {log_density(points, T_END).mean():.3f}")
plt.show()
