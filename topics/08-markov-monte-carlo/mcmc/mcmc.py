"""Markov chain Monte Carlo.

Draws samples from a 2-D density known only up to a constant, with random-walk
Metropolis-Hastings, Gibbs sampling or Hamiltonian Monte Carlo.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TARGET = "gauss"    # gauss, banana, bimodal, donut
SAMPLER = "mh"      # mh (random-walk Metropolis-Hastings), gibbs, hmc (Hamiltonian)
RHO = 0.9           # correlation of the gauss target
STEP = 0.5          # size s of a random-walk step; HMC uses the time step 0.3 s
LEAPFROG = 20       # HMC: leapfrog steps per move
ITERATIONS = 3000
SEED = 2


def log_p(x, y):
    """Log of the target density, without its normalizing constant."""
    if TARGET == "gauss":
        return -(x**2 - 2 * RHO * x * y + y**2) / (2 * (1 - RHO**2))
    if TARGET == "banana":
        return -x**2 / 2 - (y - 0.5 * x**2 + 1.5) ** 2 / (2 * 0.25)
    if TARGET == "bimodal":
        return np.logaddexp(-((x + 1.8) ** 2 + (y + 1.2) ** 2) / 0.5,
                            -((x - 1.8) ** 2 + (y - 1.2) ** 2) / 0.5)
    return -(np.hypot(x, y) - 2) ** 2 / (2 * 0.1)


def metropolis_step(now):
    """Propose a random move. Uphill is always accepted, downhill with probability p(new) / p(now)."""
    new = now + rng.normal(0, STEP, 2)
    accept = np.log(rng.random()) < log_p(*new) - log_p(*now)
    return [new if accept else now], accept, [now, new]


def gibbs_step(now):
    """Redraw x from p(x | y), then y from p(y | x). Both are read off a fine grid."""
    grid = np.linspace(-5, 5, 400)

    def draw(log_density):
        p = np.exp(log_density - log_density.max())
        return rng.choice(grid, p=p / p.sum()) + rng.uniform(-0.5, 0.5) * (grid[1] - grid[0])

    halfway = np.array([draw(log_p(grid, now[1])), now[1]])
    new = np.array([halfway[0], draw(log_p(halfway[0], grid))])
    return [halfway, new], True, [now, halfway, new]


def hmc_step(now):
    """Give the point a random push and let it roll over the landscape -log p without friction."""
    def slope(q, h=1e-4):
        return np.array([log_p(q[0] + h, q[1]) - log_p(q[0] - h, q[1]),
                         log_p(q[0], q[1] + h) - log_p(q[0], q[1] - h)]) / (2 * h)

    eps, q, push = 0.3 * STEP, now, rng.normal(size=2)
    energy = -log_p(*q) + push @ push / 2
    path = [q]
    for _ in range(LEAPFROG):
        push = push + eps / 2 * slope(q)
        q = q + eps * push
        push = push + eps / 2 * slope(q)
        path.append(q)
        if np.abs(q).max() > 1e6:   # time step too long: the path flies away and will be rejected
            break
    new_energy = -log_p(*q) + push @ push / 2
    accept = np.log(rng.random()) < energy - new_energy   # corrects the error of the finite time step
    return [q if accept else now], accept, path


def effective_sample_size(x):
    """Number of independent draws that would be as informative as these correlated ones."""
    d, n, total = x - x.mean(), len(x), 0.0
    if not d.any():
        return 1.0
    for k in range(1, min(n // 2, 500)):
        r = d[k:] @ d[:n - k] / (n - k) / x.var()
        if r < 0.05:
            break
        total += r
    return n / (1 + 2 * total)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
step = {"mh": metropolis_step, "gibbs": gibbs_step, "hmc": hmc_step}[SAMPLER]
start = {"bimodal": (-1.8, -1.2), "donut": (2.0, 0.0)}.get(TARGET, (0.0, 0.0))
samples, accepted, moves = [np.array(start)], [], []
for _ in range(ITERATIONS):
    new, accept, path = step(samples[-1])
    samples += new
    accepted.append(accept)
    moves.append((np.array(path), accept))
samples = np.array(samples[1:])
ess = effective_sample_size(samples[-4000:, 0])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["moves", "samples"], ["trace", "trace"]], figsize=(9, 7),
                             height_ratios=[2.2, 1], layout="constrained")
g = np.linspace(-4, 4, 200)
density = np.exp(log_p(*np.meshgrid(g, g)))
for key in ("moves", "samples"):
    ax[key].imshow(density, origin="lower", extent=(-4, 4, -4, 4), alpha=0.7)
    ax[key].set(xlabel="x₁", ylabel="x₂", xlim=(-4, 4), ylim=(-4, 4))
    ax[key].grid(False)
labels = {True: "accepted", False: "rejected"}
for path, accept in moves[-5 if SAMPLER == "hmc" else -40:]:
    ax["moves"].plot(*path.T, color="C2" if accept else "C7", ls="-" if accept else ":", lw=1.5,
                     label=labels.pop(accept, None))
ax["moves"].plot(*samples[-1], "ko", label="current point")
ax["moves"].set_title("the last moves (blue: target density)")
ax["moves"].legend(loc="upper left")
ax["samples"].plot(*samples[-3000:].T, ".", ms=3, alpha=0.4, color="C1")
ax["samples"].set_title(f"{len(samples[-3000:])} samples")
ax["trace"].plot(samples[-500:, 0], lw=1.2)
ax["trace"].set(title="trace of x₁, last 500 samples", xlabel="sample", ylabel="x₁",
                xlim=(0, 500), ylim=(-4, 4))

print(f"samples            {len(samples)}")
print(f"acceptance         {np.mean(accepted):.1%}")
print(f"ESS of x₁          {ess:.0f}   {ess / len(samples[-4000:]):.3f} per sample")
print(f"mean of x₁, x₂     {samples[:, 0].mean():.2f}, {samples[:, 1].mean():.2f}")
plt.show()
