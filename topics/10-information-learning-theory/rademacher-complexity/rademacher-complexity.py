"""Rademacher complexity: how well can a class fit pure noise?

Fits step functions with at most k sign switches to coin flips and to real
labels, exactly, and turns the first result into a bound on the true error.
"""
from math import comb, log

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
K = 12             # sign switches allowed (0 to 40)
N = 300            # examples
FLIPPED = 0.15     # share of labels flipped at random
VALUES = None      # number of different inputs: None (all different), 60, 20, 8
ROUNDS = 200       # rounds of coin flips
SEED = 2

K_MAX, DELTA = 40, 0.05
SWITCHES = np.array([0.22, 0.5, 0.8])            # the true rule changes sign here
rng = np.random.default_rng(SEED)


def truth(x):
    return np.where(np.searchsorted(SWITCHES, x) % 2 == 0, 1, -1)


def best_fit(sums):
    """Best agreement of a step function with the targets, for every k at once.

    sums[r, i]: sum of the targets at input i in round r. score[s][r, k] is the best
    total so far with at most k switches and current sign s. Dynamic programming.
    """
    rounds, m = sums.shape
    plus, minus = np.zeros((2, rounds, K_MAX + 1))
    came_from_other = np.zeros((m, 2, rounds, K_MAX + 1), bool)
    for i in range(m):
        if i > 0:                                 # switching sign costs one of the k switches
            switch_to_plus, switch_to_minus = np.full((2, rounds, K_MAX + 1), -np.inf)
            switch_to_plus[:, 1:], switch_to_minus[:, 1:] = minus[:, :-1], plus[:, :-1]
            came_from_other[i] = switch_to_plus > plus, switch_to_minus > minus
            plus, minus = np.maximum(plus, switch_to_plus), np.maximum(minus, switch_to_minus)
        plus, minus = plus + sums[:, [i]], minus - sums[:, [i]]
    return np.stack([plus, minus]), came_from_other


def read_rule(score, came_from_other, k, r=0):
    """Walk back through the choices to get the sign of the best rule at every input."""
    s, signs = int(score[1, r, k] > score[0, r, k]), []
    for step in came_from_other[::-1]:
        signs.append(1 - 2 * s)
        if step[s, r, k]:
            s, k = 1 - s, k - 1
    return np.array(signs[::-1])


# --- compute ------------------------------------------------------------
x = rng.random(N)
if VALUES:
    x = (np.floor(x * VALUES) + 0.5) / VALUES
x.sort()
y = truth(x) * np.where(rng.random(N) < FLIPPED, -1, 1)
places, group = np.unique(x, return_inverse=True)
total = lambda t: np.stack([np.bincount(group, row, len(places)) for row in np.atleast_2d(t)])

coins = rng.choice([-1, 1], (ROUNDS, N))
coin_score, coin_path = best_fit(total(coins))
agreement = coin_score.max(0) / N                 # rounds × k
complexity = agreement.mean(0)                    # the empirical Rademacher complexity

score, path = best_fit(total(y))
train_error = (1 - score.max(0)[0] / N) / 2
fresh = (np.arange(VALUES or 3000) + 0.5) / (VALUES or 3000)    # all inputs that can occur
borders = (places[1:] + places[:-1]) / 2
nearest = np.searchsorted(borders, fresh)         # a new input gets the sign of the nearest place seen
disagree = [np.mean(read_rule(score, path, k)[nearest] != truth(fresh)) for k in range(K_MAX + 1)]
true_error = FLIPPED + (1 - 2 * FLIPPED) * np.array(disagree)

labelings = [2 * sum(comb(N - 1, i) for i in range(k + 1)) for k in range(K_MAX + 1)]  # growth function
counting = np.sqrt([2 * log(c) / N for c in labelings])
luck = 3 * np.sqrt(np.log(2 / DELTA) / (2 * N))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["real", "real"], ["coins", "coins"], ["hist", "bounds"]], figsize=(9, 7.5),
                             height_ratios=[1, 1, 2], layout="constrained")
coin_error = (1 - agreement[0, K]) / 2
for key, t, rule, color, name in [
        ("real", y, read_rule(score, path, K), "C0", f"real labels: training error {train_error[K]:.1%}"),
        ("coins", coins[0], read_rule(coin_score, coin_path, K), "C1", f"coin flips: training error {coin_error:.1%}")]:
    right = rule[group] == t
    ax[key].plot(x[right], 1.25 * t[right], "|", color="0.5", ms=7)
    ax[key].plot(x[~right], 1.25 * t[~right], "|", color="C7", ms=7)
    ax[key].step(places, rule, where="mid", color=color, lw=2)
    ax[key].set(title=name, ylim=(-1.7, 1.7), xlim=(0, 1), yticks=[-1, 1])
ax["coins"].set_xlabel("input x  (red ticks: examples the best rule gets wrong)")
ax["hist"].hist(agreement[:, K], 24, color="C1")
ax["hist"].axvline(complexity[K], color="k", label=f"mean = {complexity[K]:.3f}")
ax["hist"].set(xlabel="best agreement with one set of coin flips", ylabel="rounds", title=f"{ROUNDS} rounds, k = {K}")
ax["hist"].legend()
for values, style, name in [(train_error + counting + luck, "C6--", "VC-style bound"),
                            (train_error + complexity + luck, "C1", "Rademacher bound"),
                            (true_error, "C2", "true error"), (train_error, "C0", "training error")]:
    ax["bounds"].plot(values, style, lw=2, label=name)
ax["bounds"].axvline(K, color="k", ls="--", lw=1)
ax["bounds"].set(xlabel="switches allowed k", ylabel="error rate", ylim=(0, 1.3), title="training error and what it promises")
ax["bounds"].legend(ncols=2)

print(f"training error          {train_error[K]:.1%}")
print(f"true error              {true_error[K]:.1%}")
print(f"Rademacher complexity   {complexity[K]:.3f}")
print(f"counting term           {counting[K]:.3f}")
print(f"luck term               {luck:.3f}")
print(f"k with lowest bound     {np.argmin(train_error + complexity)}")
print(f"k with lowest error     {np.argmin(true_error)}   (the true rule has 3 switches)")
plt.show()
