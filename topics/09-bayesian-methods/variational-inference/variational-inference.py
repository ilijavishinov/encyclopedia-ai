"""Variational inference: fit a simple q to a complicated p.

Moves a single Gaussian q towards a two-peaked target p by gradient descent on a KL divergence,
once in each direction: reverse KL picks one peak, forward KL spreads over both.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
DIRECTION = "reverse"  # reverse = KL(q || p), variational inference; forward = KL(p || q), moment matching
SEPARATION = 5.0       # distance between the two modes, 0 to 6
WEIGHT = 0.6           # weight of the left mode, 0.1 to 0.9
STARTS = [(1.2, 0.8), (-4.5, 2.0), (0.0, 2.0)]  # starting points (mean, std) of q; the page uses the first
LEARNING_RATE = 0.25

x = np.linspace(-8, 8, 600)
dx = x[1] - x[0]
TINY = 1e-300          # keeps log(0) out
p = WEIGHT * norm.pdf(x, -SEPARATION / 2, 0.8) + (1 - WEIGHT) * norm.pdf(x, SEPARATION / 2, 0.8)


def KL(m, log_s, direction):
    """KL divergence between q = N(m, s²) and p, as a sum over the grid x. m and log_s may be arrays."""
    m, s = np.asarray(m)[..., None], np.exp(np.asarray(log_s))[..., None]
    q = norm.pdf(x, m, s) + TINY
    target = p + TINY
    inside = q * np.log(q / target) if direction == "reverse" else target * np.log(target / q)
    return inside.sum(-1) * dx


def optimise(m, s, direction, h=1e-3):
    """Gradient descent on (m, log s); log s because a std must stay positive."""
    log_s, path = np.log(s), [(m, np.log(s))]
    for _ in range(2000):
        grad_m = (KL(m + h, log_s, direction) - KL(m - h, log_s, direction)) / (2 * h)
        grad_s = (KL(m, log_s + h, direction) - KL(m, log_s - h, direction)) / (2 * h)
        if abs(grad_m) + abs(grad_s) < 1e-4:
            break
        m = np.clip(m - LEARNING_RATE * grad_m, -6, 6)
        log_s = np.clip(log_s - LEARNING_RATE * grad_s, np.log(0.1), np.log(5))
        path.append((m, log_s))
    return np.array(path)


paths = [optimise(m, s, DIRECTION) for m, s in STARTS]
true_mean = (p * x).sum() * dx
true_sd = np.sqrt((p * (x - true_mean) ** 2).sum() * dx)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 7.8), layout="constrained")
top.fill_between(x, p, color="k", alpha=0.1)
top.plot(x, p, "k", lw=2, label="target p(z)")
m_grid, s_grid = np.linspace(-6, 6, 121), np.linspace(np.log(0.1), np.log(5), 81)
surface = KL(*np.meshgrid(m_grid, s_grid), DIRECTION)
height = np.log1p(surface - surface.min())          # logarithmic, to see the shape of the valleys
mesh = bottom.contourf(m_grid, s_grid, height, 25, cmap="Blues_r", vmax=np.quantile(height, 0.9))
bottom.contour(m_grid, s_grid, height, 25, colors="white", linewidths=0.4)
for i, path in enumerate(paths):
    color = f"C{i + 1}"
    m, log_s = path[-1]
    top.plot(x, norm.pdf(x, m, np.exp(log_s)), color=color, lw=2.2, ls="-" if i == 0 else "--",
             label=f"q from start {i + 1}: m = {m:.2f}, s = {np.exp(log_s):.2f}")
    bottom.plot(*path.T, color=color, lw=2)
    bottom.plot(*path[0], "o", color="white", mec=color, mew=2, ms=8, label=f"start {i + 1}")
    bottom.plot(*path[-1], "o", color=color, mec="k", ms=10)
top.set(title=f"{DIRECTION} KL: where gradient descent ends", xlabel="z", ylabel="density",
        xlim=(-7, 7), ylim=(0, 0.7))
top.legend(loc="upper right", ncols=2)
bottom.grid(False)
bottom.set(title=f"{DIRECTION} KL for every q (dark = low) and the paths taken", xlabel="mean m",
           ylabel="std s (log scale)")
bottom.set_yticks(np.log([0.1, 0.25, 0.5, 1, 2, 4]), ["0.1", "0.25", "0.5", "1", "2", "4"])
bottom.legend(loc="lower right", ncols=3)

print(f"target p            mean {true_mean:.3f}, std {true_sd:.3f}")
print(f"{DIRECTION} KL       start (m, s)        end (m, s)       KL(q||p)   KL(p||q)")
for (m0, s0), path in zip(STARTS, paths):
    m, log_s = path[-1]
    print(f"                 ({m0:5.2f}, {s0:.2f})  ->  ({m:5.2f}, {np.exp(log_s):.2f})     "
          f"{KL(m, log_s, 'reverse'):.4f}     {KL(m, log_s, 'forward'):.4f}")
plt.show()
