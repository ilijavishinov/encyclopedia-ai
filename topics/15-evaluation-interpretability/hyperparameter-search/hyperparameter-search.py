"""Hyperparameter search: grid, random and successive halving on one budget.

A toy "validation loss after e epochs" stands in for real training. Extra hyperparameters that do
not matter cost the grid most of its budget; early stopping lets successive halving try many more.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "random"     # grid, random, sh (successive halving)
BUDGET = 9            # in full trainings of 27 epochs
EXTRA = 2             # extra hyperparameters that do not matter (0 to 3)
DECAY_WEIGHT = 0.3    # importance of weight decay (0 = irrelevant)
HORIZON_BIAS = 0.1    # > 0: high learning rates look good early
SEED = 1
REPEATS = 40          # searches averaged in the right-hand plot

EPOCHS, ETA, RUNGS = 27, 3, [1, 3, 9, 27]   # successive halving keeps the best 1/3 at each rung
LOW, HIGH = np.array([-5.0, -6.0]), np.array([-1.0, -1.0])   # log10 learning rate, log10 weight decay
OPTIMUM = np.array([-2.35, -4.4])
NAMES = {"grid": "grid search", "random": "random search", "sh": "successive halving"}


def loss(c, epochs=EPOCHS):
    """Noise-free validation loss of configurations c[..., (log lr, log wd)] after some epochs."""
    x, y = c[..., 0], c[..., 1]
    final = (0.08 + 0.2 * (x - OPTIMUM[0]) ** 2 + 0.15 * DECAY_WEIGHT * (y - OPTIMUM[1]) ** 2
             + 0.004 * np.sin(3 * x) * np.cos(2.5 * y))
    speed = 6 * 10 ** (HORIZON_BIAS * (x - OPTIMUM[0]))      # how fast this configuration converges
    return final + 0.4 * np.exp(-speed * epochs / EPOCHS)


def observe(c, epochs, rng):
    return loss(c, epochs) + rng.normal(0, 0.003, len(c))


def grid_configs(budget):
    """k values per knob, for ALL knobs. The extra ones do not change the loss, so runs are repeated."""
    k = int(budget ** (1 / (2 + EXTRA)) + 1e-9)
    ticks = (np.arange(k) + 0.5) / k
    unit = np.stack(np.meshgrid(ticks, ticks), -1).reshape(-1, 2)
    return LOW + (HIGH - LOW) * np.tile(unit, (k**EXTRA, 1))


def search(method, budget, rng):
    """Returns configurations, epochs each one was trained for, and the index of the winner."""
    if method == "grid":
        configs = grid_configs(budget)
    else:
        n = 9 * budget if method == "sh" else budget
        configs = rng.uniform(LOW, HIGH, (n, 2))
    if method != "sh":
        score = observe(configs, EPOCHS, rng)
        return configs, np.full(len(configs), EPOCHS), score.argmin()

    alive, trained = np.arange(len(configs)), np.zeros(len(configs), int)
    for epochs in RUNGS:
        score = observe(configs[alive], epochs, rng)
        trained[alive] = epochs
        alive = alive[np.argsort(score)]                     # best first
        if epochs < EPOCHS:
            alive = alive[:max(1, len(alive) // ETA)]
    return configs, trained, alive[0]


# --- compute ------------------------------------------------------------
lr, wd = np.linspace(LOW[0], HIGH[0], 201), np.linspace(LOW[1], HIGH[1], 201)
landscape = loss(np.stack(np.meshgrid(lr, wd), -1))
lowest = landscape.min()

rng = np.random.default_rng(SEED)
configs, trained, best = search(METHOD, BUDGET, rng)
budgets = [4, 6, 9, 12, 16, 25, 36, 49, 64, 81, 100]


def mean_regret(method, budget):
    """Final loss of the chosen configuration minus the lowest possible loss, averaged over searches."""
    winners = []
    for _ in range(REPEATS):
        tried, _, winner = search(method, budget, rng)
        winners.append(tried[winner])
    return np.maximum(loss(np.array(winners)) - lowest, 1e-5).mean()


regret = {m: [mean_regret(m, b) for b in budgets] for m in NAMES}

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5.4), layout="constrained")
left.imshow(np.sqrt(landscape - lowest), origin="lower", aspect="auto", extent=(LOW[0], HIGH[0], LOW[1], HIGH[1]), cmap="Blues_r")
left.contour(lr, wd, landscape - lowest, levels=[0.01, 0.05, 0.15, 0.3], colors="white", linewidths=1)
left.grid(False)
left.scatter(*configs.T, s=12 + 4 * trained, color="C1", edgecolor="white", lw=0.7, label="tried (bigger = more epochs)")
left.plot(*configs[best], "o", ms=15, mfc="none", mec="k", mew=2.5, label="chosen")
left.plot(*OPTIMUM, "x", ms=9, mew=2.5, color="C7", label="true optimum")
tried_lr = np.unique(configs[:, 0].round(4))
left.vlines(tried_lr, LOW[1], LOW[1] + 0.2, color="k", lw=1.5)
left.set(title=f"{NAMES[METHOD]}, budget {BUDGET}\n(darker = lower final loss; ticks = distinct learning rates)",
         xlabel="log₁₀ learning rate", ylabel="log₁₀ weight decay", xlim=(LOW[0], HIGH[0]), ylim=(LOW[1], HIGH[1]))
left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3)

for (method, values), color in zip(regret.items(), ["C3", "C0", "C2"]):
    right.plot(budgets, values, "o-", ms=4, color=color, lw=3 if method == METHOD else 1.8, label=NAMES[method])
right.axvline(BUDGET, color="0.5", ls=":")
right.set(title=f"mean regret of {REPEATS} searches", xscale="log", yscale="log",
          xlabel="budget (full trainings)", ylabel="final loss above the optimum")
right.set_xticks([4, 9, 16, 36, 64, 100], ["4", "9", "16", "36", "64", "100"])
right.minorticks_off()
right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3)

# a configuration that stops at rung e has cost e epochs (training continues, it never restarts)
print(f"{NAMES[METHOD]}, budget {BUDGET} full trainings, {EXTRA} extra knobs")
print(f"configurations     {len(configs)}, with {len(tried_lr)} distinct learning rates")
print(f"epochs used        {trained.sum()} of {EPOCHS * BUDGET}")
print(f"chosen: final loss {loss(configs[best]):.4f}   optimum {lowest:.4f}   regret {loss(configs[best]) - lowest:.3f}")
print("\nmean regret  " + "".join(f"{f'B={b}':>8}" for b in budgets))
for method, values in regret.items():
    print(f"{method:<13}" + "".join(f"{v:>8.3f}" for v in values))
plt.show()
