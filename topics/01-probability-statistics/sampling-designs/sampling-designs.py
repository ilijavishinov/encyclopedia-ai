"""Sampling methods: random, stratified, cluster and systematic samples of one town.

Builds a town of 2,304 households, draws many samples of 48 with each method, and compares the spread of
the estimates with the exact standard errors.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DISTRICT_GAP = 10        # income differences between the four districts (0 to 20)
BLOCK_EFFECT = 5.0       # how similar the 16 households of one block are (0 to 10)
CORNER_EFFECT = 0        # extra income of every 8th house along a street (0 to 30)
SAMPLES = 2000
SEED = 3                 # a new seed builds a new town

ROWS, COLS, n = 36, 64, 48
N = ROWS * COLS
rng = np.random.default_rng(SEED)
row, col = np.divmod(np.arange(N), COLS)         # house numbers run along the rows
district = col // 16                             # 4 strata
block = (row // 4) * 16 + col // 4               # 144 clusters of 4 x 4 households
households = [np.flatnonzero(district == h) for h in range(4)]
members = np.array([np.flatnonzero(block == b) for b in range(144)])

town = (50 + DISTRICT_GAP * np.array([-1.2, 0.5, -0.5, 1.2])[district]
        + BLOCK_EFFECT * rng.normal(size=144)[block] + CORNER_EFFECT * (np.arange(N) % 8 == 0)
        + 8 * rng.normal(size=N))


def simple_random():
    return rng.choice(N, n, replace=False)


def stratified():
    """The same number from every district."""
    return np.concatenate([rng.choice(h, n // 4, replace=False) for h in households])


def cluster():
    """Everybody in three random blocks."""
    return members[rng.choice(144, 3, replace=False)].ravel()


def systematic():
    """Random start, then every 48th house."""
    return np.arange(rng.integers(N // n), N, N // n)


def exact_standard_errors():
    """What an infinite number of samples would show, computed from the whole town."""
    unsampled = 1 - n / N                        # finite population correction
    within = np.mean([town[h].var(ddof=1) for h in households])
    block_means = town[members].mean(axis=1)
    starts = town.reshape(n, N // n).mean(axis=0)     # one column per possible systematic sample
    return np.sqrt([unsampled * town.var(ddof=1) / n, unsampled * within / n,
                    (1 - 3 / 144) * block_means.var(ddof=1) / 3, starts.var()])


# --- compute ------------------------------------------------------------
DESIGNS = {"simple random": simple_random, "stratified": stratified, "cluster": cluster,
           "systematic": systematic}
COLORS = ["C0", "C2", "C7", "C6"]
truth = town.mean()
exact = dict(zip(DESIGNS, exact_standard_errors()))
estimates = {name: np.array([town[draw()].mean() for _ in range(SAMPLES)]) for name, draw in DESIGNS.items()}

# similarity of households in the same block: 0 = strangers, 1 = identical
between, inside = town[members].mean(1).var(ddof=1), town[members].var(axis=1, ddof=1).mean()
rho = (between - inside / 16) / (between + inside * 15 / 16)

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(4, 2, figsize=(9.5, 9), layout="constrained", width_ratios=[1.15, 1])
reach = 3 * max(exact.values())
bins = np.linspace(truth - reach, truth + reach, 80)
for (left, right), (name, draw), color in zip(axes, DESIGNS.items(), COLORS):
    chosen = draw()
    left.imshow(town.reshape(ROWS, COLS), vmin=truth - 2.4 * town.std(), vmax=truth + 3.5 * town.std())
    left.scatter(col[chosen], row[chosen], s=14, color="C1", edgecolor="k", lw=0.5)
    for edge in (15.5, 31.5, 47.5):
        left.axvline(edge, color="k", lw=1)
    left.grid(False)
    left.set(title=f"{name}: one sample", xticks=[], yticks=[])
    right.hist(estimates[name].clip(bins[0], bins[-1]), bins, color=color, alpha=0.75)
    right.axvline(truth, color="k", ls="--", lw=1.2)
    right.axvspan(truth - 1.96 * exact[name], truth + 1.96 * exact[name], color=color, alpha=0.12)
    right.set(title=f"{SAMPLES:,} samples, standard error {exact[name]:.2f}", yticks=[])
axes[-1, 1].set_xlabel("estimated mean income")

print(f"true mean {truth:.2f}, similarity within blocks ρ = {rho:.2f}\n")
print(f"{'':<15}{'average':>8}{'SE, simulated':>15}{'SE, exact':>11}{'vs random':>11}")
for name, e in estimates.items():
    ratio = (exact[name] / exact["simple random"])**2
    print(f"{name:<15}{e.mean():>8.2f}{e.std():>15.2f}{exact[name]:>11.2f}{ratio:>10.2f}×")
print("(last column: variance relative to simple random sampling)")
print(f"\ndesign effect 1 + (16 - 1)ρ = {1 + 15 * rho:.1f}")
plt.show()
