"""Maximum likelihood: which parameters make the data most probable?

Fits a normal distribution to a few points, once with the closed-form answer and
once by gradient ascent on the log-likelihood surface.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MU = -1.5            # your guess for the mean (-4 to 4); gradient ascent starts here
SIGMA = 2.5          # your guess for the standard deviation (0.2 to 4)
N = 12               # number of data points
TRUE_MU = 0.8
TRUE_SIGMA = 1.1
LEARNING_RATE = 0.08
SEED = 5


def density(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def log_likelihood(mu, sigma):
    """Sum of the log densities of all points, for single values or whole grids of mu and sigma."""
    squared_error = sum((x - mu) ** 2 for x in data)
    return -N * np.log(sigma) - N / 2 * np.log(2 * np.pi) - squared_error / (2 * sigma**2)


def gradient_ascent(mu, sigma, max_steps=5000):
    """Climb on (mu, log sigma): the logarithm keeps sigma positive."""
    path = [(mu, sigma)]
    for _ in range(max_steps):
        slope_mu = np.mean(data - mu) / sigma**2                       # slopes per data point
        slope_log_sigma = np.mean((data - mu) ** 2) / sigma**2 - 1
        mu = np.clip(mu + LEARNING_RATE * slope_mu, -4, 4)
        sigma = np.exp(np.clip(np.log(sigma) + LEARNING_RATE * slope_log_sigma, np.log(0.2), np.log(4)))
        path.append((mu, sigma))
        if abs(slope_mu) + abs(slope_log_sigma) < 1e-3:
            break
    return np.array(path)


# --- compute ------------------------------------------------------------
data = np.random.default_rng(SEED).normal(TRUE_MU, TRUE_SIGMA, N)
mu_hat = data.mean()
sigma_hat = np.sqrt(np.mean((data - mu_hat) ** 2))   # 1/n, not 1/(n - 1)
best = log_likelihood(mu_hat, sigma_hat)
path = gradient_ascent(MU, SIGMA)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
x = np.linspace(-6, 6, 400)
left.plot(x, density(x, TRUE_MU, TRUE_SIGMA), "--", color="0.5", label="true distribution")
left.plot(x, density(x, mu_hat, sigma_hat), color="C2", label="maximum likelihood fit")
left.plot(x, density(x, MU, SIGMA), color="C0", lw=2.2, label="your guess")
left.vlines(data, 0, density(data, MU, SIGMA), color="C1", lw=2, label="likelihood of each point")
left.plot(data, np.zeros(N), "o", color="C1", ms=5)
left.set(title="the data under your guess", xlabel="x", ylabel="density")
left.set_ylim(top=1.35 * left.get_ylim()[1])
left.legend(ncols=2, loc="upper center")

mu_grid, sigma_grid = np.meshgrid(np.linspace(-4, 4, 200), np.linspace(0.2, 4, 200))
surface = log_likelihood(mu_grid, sigma_grid) - best       # 0 at the peak
right.imshow(np.exp(surface / max(2, N / 8)), origin="lower", extent=(-4, 4, 0.2, 4), aspect="auto", vmin=0)
right.plot(*path.T, color="C3", lw=2, label=f"gradient ascent, {len(path) - 1} steps")
right.plot(MU, SIGMA, "o", mfc="none", mec="k", mew=2, ms=9, label="your guess")
right.plot(mu_hat, sigma_hat, "x", color="C1", mew=2.5, ms=9, label="maximum")
right.grid(False)
right.set(title="log-likelihood ℓ(μ, σ): darker is higher", xlabel="μ", ylabel="σ")
right.set(xlim=(-4, 4), ylim=(min(0.2, 0.9 * sigma_hat), 4))
right.legend()

print(f"{'':<18}{'μ':>8}{'σ':>8}{'log-likelihood':>16}")
for name, mu, sigma in [("your guess", MU, SIGMA), ("gradient ascent", *path[-1]),
                        ("closed form", mu_hat, sigma_hat), ("truth", TRUE_MU, TRUE_SIGMA)]:
    print(f"{name:<18}{mu:>8.3f}{sigma:>8.3f}{log_likelihood(mu, sigma):>16.2f}")
plt.show()
