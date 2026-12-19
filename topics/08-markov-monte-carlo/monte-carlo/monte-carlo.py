"""Monte Carlo: computing with random numbers.

Estimates pi by throwing darts, or the area under a narrow peak with uniform and with
importance sampling, and checks that the error shrinks like one over the square root of n.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PROBLEM = "pi"   # pi (darts), unif or imp (area of a narrow peak with uniform or importance sampling)
N = 10000        # number of samples
SEED = 9
REPEATS = 200    # independent runs behind the error plot

Q_MEAN, Q_SD = 0.78, 0.06   # importance sampling draws x from this normal distribution


def normal_pdf(x, mean, sd):
    return np.exp(-((x - mean) / sd) ** 2 / 2) / (sd * np.sqrt(2 * np.pi))


def f(x):
    """A sharp bump at 0.8. We want its area between 0 and 1."""
    return np.exp(-((x - 0.8) ** 2) / (2 * 0.03**2))


def sample(problem, shape, rng):
    """Returns the random points and the values whose plain average is the estimate."""
    if problem == "pi":
        points = rng.uniform(-1, 1, (*shape, 2))
        inside = (points**2).sum(-1) <= 1
        return points, 4.0 * inside               # 4 x (share of darts inside the circle)
    if problem == "unif":
        x = rng.random(shape)
        return x, f(x)
    x = rng.normal(Q_MEAN, Q_SD, shape)
    inside = (x >= 0) & (x <= 1)
    return x, np.where(inside, f(x) / normal_pdf(x, Q_MEAN, Q_SD), 0)   # divide by how often x is drawn


def exact(problem):
    """True value and standard deviation of one sample, by summing over a very fine grid."""
    if problem == "pi":
        return np.pi, 4 * np.sqrt(np.pi / 4 * (1 - np.pi / 4))
    x = (np.arange(200000) + 0.5) / 200000
    density = 1 if problem == "unif" else normal_pdf(x, Q_MEAN, Q_SD)
    truth = f(x).mean()
    return truth, np.sqrt((f(x) ** 2 / density).mean() - truth**2)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
points, values = sample(PROBLEM, (N,), rng)
n = np.arange(1, N + 1)
running = np.cumsum(values) / n
truth, sigma = exact(PROBLEM)
standard_error = values.std() / np.sqrt(N)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["points", "errors"], ["running", "running"]], figsize=(9, 7.5),
                             height_ratios=[1.4, 1], layout="constrained")
if PROBLEM == "pi":
    show = points[:6000]
    inside = (show**2).sum(1) <= 1
    ax["points"].scatter(*show[inside].T, s=2, label="inside")
    ax["points"].scatter(*show[~inside].T, s=2, label="outside")
    ax["points"].add_patch(plt.Circle((0, 0), 1, fill=False, lw=1.5))
    ax["points"].set(title=f"{values.mean() / 4:.1%} of the darts are inside", aspect="equal",
                     xlim=(-1.05, 1.05), ylim=(-1.05, 1.05))
else:
    x = np.linspace(0, 1, 500)
    ax["points"].fill_between(x, f(x), color="C2", alpha=0.2)
    ax["points"].plot(x, f(x), color="C2", label="f(x), we want this area")
    if PROBLEM == "imp":
        ax["points"].plot(x, normal_pdf(x, Q_MEAN, Q_SD) / normal_pdf(Q_MEAN, Q_MEAN, Q_SD), "--", color="C6",
                          label="proposal q(x), scaled")
    ax["points"].plot(points[-400:], np.full(min(N, 400), -0.04), "|", ms=9, alpha=0.4, label="sampled x")
    ax["points"].set(title="integrand and samples", xlabel="x", xlim=(0, 1), ylim=(-0.1, 1.35))
    ax["points"].legend(loc="upper left")

sizes = np.unique(np.geomspace(10, N, 25).astype(int))
for i, problem in enumerate(["pi"] if PROBLEM == "pi" else ["unif", "imp"]):
    goal, sd = exact(problem)
    runs = np.cumsum(sample(problem, (REPEATS, N), rng)[1], axis=1)[:, sizes - 1] / sizes
    name = {"pi": "darts", "unif": "uniform", "imp": "importance"}[problem]
    rmse = np.sqrt(((runs - goal) ** 2).mean(0))
    ax["errors"].loglog(sizes, rmse, "o", ms=4, color=f"C{6 * i}", label=f"{name}, {REPEATS} runs")
    ax["errors"].loglog(sizes, sd / np.sqrt(sizes), color=f"C{6 * i}", lw=1, label="theory σ/√n")
ax["errors"].set(title="typical error: slope −½", xlabel="samples n", ylabel="root mean square error")
ax["errors"].legend()

half = 2 * sigma / np.sqrt(n)
ax["running"].fill_between(n, truth - half, truth + half, color="C2", alpha=0.2,
                           label="truth ± 2 standard errors")
ax["running"].axhline(truth, color="0.4", ls="--")
ax["running"].plot(n, running, label="running estimate")
zoom = 2.5 * sigma / np.sqrt(N / 50)
ax["running"].set(xlabel="samples so far", xlim=(1, N), ylim=(truth - zoom, truth + zoom))
ax["running"].legend(loc="upper right")

print(f"samples n             {N}")
print(f"estimate              {running[-1]:.5f}")
print(f"truth                 {truth:.5f}")
print(f"absolute error        {abs(running[-1] - truth):.5f}")
print(f"standard error σ/√n   {standard_error:.5f}   exact {sigma / np.sqrt(N):.5f}")
plt.show()
