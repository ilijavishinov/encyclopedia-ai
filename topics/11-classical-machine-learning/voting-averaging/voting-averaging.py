"""Voting & model averaging.

Voters see the same case through partly shared noise. A hard vote counts heads, a soft vote
averages probabilities. How does the accuracy of the team grow with its size?
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom, norm

# --- knobs (same as on the page) ---------------------------------------
P = 0.7               # accuracy of one voter
RHO = 0.2             # correlation between the voters' scores
M = 15                # number of voters (odd)
GUESSERS = 0.0        # share of voters who flip a coin but claim to be 98% sure
CASES = 40_000        # simulated cases for the soft vote
SEED = 8
M_MAX = 61

rng = np.random.default_rng(SEED)
sigmoid = lambda z: 1 / (1 + np.exp(-z))
d = 2 * norm.ppf(P)                        # distance between the two classes that makes one voter P accurate


def count_guessers(m):
    return np.floor(m * GUESSERS + 0.5).astype(int)


def simulate(cases):
    """Probability each voter gives to the true class. Columns are voters.

    Score = +d/2 + shared noise + private noise, with variance 1. An honest voter reports sigmoid(d * score).
    """
    shared, private = rng.normal(size=(cases, 1)), rng.normal(size=(cases, M_MAX))
    score = d / 2 + np.sqrt(RHO) * shared + np.sqrt(1 - RHO) * private
    honest = sigmoid(max(0.02, abs(d)) * score)
    coin = np.where(private > 0, sigmoid(4), sigmoid(-4))
    is_guesser = np.diff(count_guessers(np.arange(M_MAX + 1))) > 0
    return np.where(is_guesser, coin, honest), is_guesser


def hard_vote(m, guessers_count=True):
    """Exact accuracy of the majority (a tie counts half), averaged over the shared noise."""
    z = np.linspace(-4.5, 4.5, 121) if RHO > 0 else np.zeros(1)
    weight = norm.pdf(z) / norm.pdf(z).sum()
    q = norm.cdf((norm.ppf(P) + np.sqrt(RHO) * z) / np.sqrt(1 - RHO))   # accuracy given the shared noise
    bad = count_guessers(m)
    good = m - bad
    votes = binom.pmf(np.arange(good + 1)[:, None], good, q) @ weight   # distribution of right votes
    if guessers_count:
        votes = np.convolve(votes, binom.pmf(np.arange(bad + 1), bad, 0.5))
    right, needed = np.arange(len(votes)), (len(votes) - 1) / 2
    return votes[right > needed].sum() + votes[right == needed].sum() / 2


# --- compute ------------------------------------------------------------
p, is_guesser = simulate(CASES)
sizes = np.arange(1, M_MAX + 1, 2)
average = p.cumsum(axis=1) / np.arange(1, M_MAX + 1)
soft = np.mean(average > 0.5, axis=0)[sizes - 1]
hard = np.array([hard_vote(m) for m in sizes])
no_guessers = np.array([hard_vote(m, guessers_count=False) for m in sizes])
ceiling = norm.cdf(norm.ppf(P) / np.sqrt(RHO)) if RHO > 0 else float(P > 0.5) + 0.5 * (P == 0.5)

# the case in which the two rules disagree most clearly
votes = (p[:, :M] > 0.5).sum(axis=1)
disagree = (votes > M / 2) != (average[:, M - 1] > 0.5)
case = p[np.argmax(disagree * abs(average[:, M - 1] - 0.5)), :M]
mean = case.mean()

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 1, figsize=(8.5, 7.5), layout="constrained")
colors = np.where(case > 0.5, "C0", "C1")
bars = ax[0].bar(np.arange(1, M + 1), case - 0.5, 0.64, bottom=0.5, color=colors)
for bar, bad in zip(bars, is_guesser):
    bar.set_alpha(0.35 if bad else 1)
ax[0].axhline(0.5, color="k", lw=0.8)
ax[0].axhline(mean, color="C6", ls="--", lw=2, label=f"average probability {mean:.2f}")
note = " (pale: guessers)" if GUESSERS else ""
ax[0].set(title=f"one case: {(case > 0.5).sum()} of {M} voters are right{note}",
          xlabel="voter", ylabel="probability given to the true class", ylim=(0, 1))
ax[0].legend()
ax[1].plot(sizes, hard, "C3", label="hard vote (exact)")
ax[1].plot(sizes, soft, "C6", label=f"soft vote ({CASES:,} simulated cases)")
if GUESSERS:
    ax[1].plot(sizes, no_guessers, "C2", label="hard vote, guessers weighted 0")
ax[1].axhline(P, color="0.5", ls="--", label="one good voter")
ax[1].axhline(ceiling, color="k", ls=":", label="ceiling for M → ∞")
ax[1].axvline(M, color="0.6", lw=1)
ax[1].set(title="accuracy of the team", xlabel="number of voters M", ylabel="accuracy")
ax[1].legend()

k = list(sizes).index(M)
print(f"one voter {P:.0%};  {M} voters: hard vote {hard[k]:.1%}, soft vote {soft[k]:.1%};  "
      f"ceiling {ceiling:.1%}")
if GUESSERS:
    print(f"hard vote with the guessers weighted 0: {no_guessers[k]:.1%}")
print(f"the case shown: squared error of the average {(mean - 1) ** 2:.3f} = average member "
      f"{np.mean((case - 1) ** 2):.3f} - disagreement {np.mean((case - mean) ** 2):.3f}")
plt.show()
