"""Derivative-free optimization: Nelder-Mead, (1+1)-ES and CMA-ES.

Three optimizers that only see function values search for the minimum of a 2-D
function. CMA-ES also learns the shape of the landscape from rankings alone.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FUNCTION = "rosenbrock"  # rosenbrock, ellipse, rastrigin (minimum value 0)
POPULATION = 6           # CMA-ES samples per generation, 4 to 40
STEP = 0.5               # initial step size, 0.05 to 3
NOISE = 0.0              # sd of the noise added to every evaluation, 0 to 1
BUDGET = 1500            # function evaluations per method
SEED = 3

FUNCTIONS = {            # name: (f, start, x1 range, x2 range)
    "rosenbrock": (lambda x, y: (1 - x)**2 + 100 * (y - x**2)**2, (-1.5, 2.5), (-2, 2), (-1, 3)),
    "ellipse": (lambda x, y: (x + y)**2 / 2 + 100 * (x - y)**2 / 2, (-2.4, 1.6), (-3, 3), (-3, 3)),
    "rastrigin": (lambda x, y: 20 + x**2 + y**2 - 10 * (np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y)),
                  (3.3, -3.7), (-5.12, 5.12), (-5.12, 5.12)),
}
f, START, X_RANGE, Y_RANGE = FUNCTIONS[FUNCTION]
START = np.array(START)


class Counter:
    """Noisy function values for one optimizer, with a record of (evaluations so far, true f)."""

    def __init__(self, stream):
        self.rng, self.used, self.history = np.random.default_rng(3 * SEED + stream), 0, []

    def __call__(self, x):
        self.used += 1
        return f(*x) + NOISE * self.rng.normal()

    def record(self, x):
        self.history.append((self.used, f(*x)))


def nelder_mead():
    """A triangle that walks downhill: replace its worst corner, or shrink towards the best one."""
    see = Counter(1)
    simplex = [(see(p), p) for p in (START, START + [STEP, 0], START + [0, STEP])]
    triangles = []
    while see.used < BUDGET:
        simplex.sort(key=lambda corner: corner[0])
        triangles.append([p for _, p in simplex])
        see.record(simplex[0][1])
        (f_best, best), (f_good, good), (f_worst, worst) = simplex
        middle = (best + good) / 2

        def probe(a):                       # point on the line from the worst corner through the middle
            p = middle + a * (middle - worst)
            return see(p), p
        reflected = probe(1)
        if reflected[0] < f_best:           # great direction: try twice as far
            expanded = probe(2)
            simplex[2] = expanded if expanded[0] < reflected[0] else reflected
        elif reflected[0] < f_good:
            simplex[2] = reflected
        else:                               # overshot: contract on the better side
            contracted = probe(0.5 if reflected[0] < f_worst else -0.5)
            if contracted[0] < min(reflected[0], f_worst):
                simplex[2] = contracted
            else:
                simplex[1:] = [(see(p), p) for p in ((good + best) / 2, (worst + best) / 2)]
    return see, np.array(triangles)


def one_plus_one_es():
    """Keep a random step if it is not worse. Longer steps after a success, shorter after a failure."""
    see, x, sigma = Counter(2), START, STEP
    fx, path = see(x), [x]
    see.record(x)
    while see.used < BUDGET:
        new = x + sigma * see.rng.normal(size=2)
        f_new = see(new)
        if f_new <= fx:
            x, fx, sigma = new, f_new, sigma * 1.5
            path.append(x)
        else:
            sigma *= 1.5**-0.25             # balances at 1 success in 5 tries
        see.record(x)
    return see, np.array(path)


def cma_es():
    """Sample from a Gaussian, move it to the best half, and stretch it along the steps that worked."""
    see, n, half = Counter(3), 2, POPULATION // 2
    w = np.log(half + 0.5) - np.log(np.arange(1, half + 1))
    w /= w.sum()                            # recombination weights: better ranks count more
    mu_eff = 1 / (w**2).sum()
    c_sigma = (mu_eff + 2) / (n + mu_eff + 5)                      # standard settings (Hansen's tutorial)
    damping = 1 + 2 * max(0, np.sqrt((mu_eff - 1) / (n + 1)) - 1) + c_sigma
    c_path = (4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n)
    c_one = 2 / ((n + 1.3)**2 + mu_eff)
    c_mu = min(1 - c_one, 2 * (mu_eff - 2 + 1 / mu_eff) / ((n + 2)**2 + mu_eff))
    typical = np.sqrt(2) * (1 - 1 / 8 + 1 / 84)                    # E|N(0, I)| in 2-D
    mean, sigma, C, path_c, path_s = START, STEP, np.eye(n), np.zeros(n), np.zeros(n)
    states, generation = [(mean, sigma**2 * C)], 0
    see.record(mean)
    while see.used < BUDGET:
        generation += 1
        variances, axes = np.linalg.eigh(C)
        root = np.sqrt(np.maximum(variances, 1e-300))
        steps, values = [], []
        for _ in range(POPULATION):
            steps.append(axes @ (root * see.rng.normal(size=n)))           # ~ N(0, C)
            values.append(see(mean + sigma * steps[-1]))
        Y = np.array(steps)[np.argsort(values)[:half]]                     # only the ranking is used
        move = w @ Y
        mean = mean + sigma * move
        whitened = axes @ (axes.T @ move / root)                           # C^(-1/2) move
        path_s = (1 - c_sigma) * path_s + np.sqrt(c_sigma * (2 - c_sigma) * mu_eff) * whitened
        length = np.linalg.norm(path_s)
        calm = length / np.sqrt(1 - (1 - c_sigma)**(2 * generation)) < (1.4 + 2 / (n + 1)) * typical
        path_c = (1 - c_path) * path_c + calm * np.sqrt(c_path * (2 - c_path) * mu_eff) * move
        rank_one = np.outer(path_c, path_c) + (not calm) * c_path * (2 - c_path) * C
        C = (1 - c_one - c_mu) * C + c_one * rank_one + c_mu * (Y.T * w) @ Y
        sigma = min(sigma * np.exp(c_sigma / damping * (length / typical - 1)), 10)    # long path: step up
        states.append((mean, sigma**2 * C))
        see.record(mean)
    return see, states, C


# --- compute ------------------------------------------------------------
nm, triangles = nelder_mead()
es, es_path = one_plus_one_es()
cma, states, C = cma_es()

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 10), height_ratios=[2, 1], layout="constrained")
X, Y = np.meshgrid(np.linspace(*X_RANGE, 250), np.linspace(*Y_RANGE, 250))
top.contourf(X, Y, np.log10(1 + f(X, Y)), levels=12, cmap="Blues", alpha=0.6)
for i, t in enumerate(triangles):
    top.fill(*t.T, facecolor="none", edgecolor="C1", lw=1.2, label=None if i else "Nelder-Mead triangles")
top.plot(*es_path.T, ".-", color="C6", lw=1.2, ms=4, label="(1+1)-ES accepted steps")
top.plot(*np.array([m for m, _ in states]).T, ".-", color="k", lw=1, ms=4, label="CMA-ES mean")
angle = np.linspace(0, 2 * np.pi, 60)
for i, (m, S) in enumerate(states[::4]):        # 2-sigma ellipse of every 4th generation
    values, axes = np.linalg.eigh(S)
    ring = m[:, None] + axes @ (2 * np.sqrt(np.maximum(values, 0))[:, None] * [np.cos(angle), np.sin(angle)])
    top.plot(*ring, color="C2", lw=1.2, label=None if i else "CMA-ES search cloud (2$\\sigma$)")
top.plot(*START, "kx", ms=9, mew=2, label="start")
top.set(title=f"{FUNCTION} (pale = low)", xlabel="$x_1$", ylabel="$x_2$", xlim=X_RANGE, ylim=Y_RANGE)
top.grid(False)
top.legend(loc="lower left", frameon=True, framealpha=0.85, edgecolor="none")
for name, see, color in [("Nelder-Mead (best corner)", nm, "C1"), ("(1+1)-ES", es, "C6"),
                         ("CMA-ES (mean)", cma, "C2")]:
    used, value = np.array(see.history).T
    bottom.semilogy(used, np.maximum(value, 1e-10), color=color, lw=2, label=name)
bottom.set(title="progress", xlabel="function evaluations", ylabel="true f", xlim=(0, BUDGET))
bottom.legend()

print(f"{FUNCTION}, noise {NOISE:g}, {BUDGET} evaluations per method")
for name, see in [("Nelder-Mead", nm), ("(1+1)-ES", es), ("CMA-ES", cma)]:
    used, value = np.array(see.history).T
    needed = f"{used[np.argmax(value < 1e-6)]:.0f}" if (value < 1e-6).any() else "never"
    print(f"{name:<12} evaluations to f < 1e-6: {needed:<6} final f {value[-1]:.2e}")
spread = np.linalg.eigvalsh(C)
print(f"CMA-ES cloud: long axis / short axis = {np.sqrt(spread[1] / spread[0]):.1f}")
plt.show()
