"""Chatbot Arena: from pairwise votes to a leaderboard.

Simulates votes between eight models of known strength and compares two ways of rating them:
online Elo updates, and a Bradley-Terry fit to all votes with bootstrap intervals.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
K = 16                  # Elo step size (2-64)
TOP_GAP = 20            # true gap between the two best models, in Elo points (0-100)
LATE_ARRIVAL = False    # True: the strongest model joins halfway through
VOTES = 6000
SEED = 17
BOOTSTRAPS = 60         # refits on resampled votes, for the 95% intervals

NAMES = ["Orion", "Vega", "Lyra", "Atlas", "Nova", "Pico", "Echo", "Dusk"]
TRUE = np.array([1200 + TOP_GAP, 1200, 1170, 1130, 1100, 1060, 1010, 950])
MODELS = len(TRUE)
rng = np.random.default_rng(SEED)


def win_probability(r_i, r_j):
    """Only the difference in rating matters: 400 points mean 10-to-1 odds."""
    return 1 / (1 + 10 ** ((r_j - r_i) / 400))


def collect_votes():
    """Random pairs of models. Returns one row per vote: model i, model j, 1 if i won."""
    votes = []
    for t in range(VOTES):
        absent = 1 if LATE_ARRIVAL and t < VOTES / 2 else 0            # Orion is model 0
        i, j = absent + rng.choice(MODELS - absent, 2, replace=False)
        votes.append((i, j, rng.random() < win_probability(TRUE[i], TRUE[j])))
    return np.array(votes, int)


def online_elo(votes):
    """After every vote the winner takes points from the loser, more if the win was a surprise."""
    ratings, history = np.full(MODELS, 1000.0), []
    for i, j, won in votes:
        surprise = won - win_probability(ratings[i], ratings[j])
        ratings[i] += K * surprise
        ratings[j] -= K * surprise
        history.append(ratings.copy())
    return np.array(history)


def bradley_terry(votes, rounds=80):
    """Maximum likelihood fit to all votes at once (MM algorithm, Hunter 2004). The order does not matter."""
    i, j, won = votes.T
    wins = np.bincount(np.where(won, i, j), minlength=MODELS)
    games = np.zeros((MODELS, MODELS))
    np.add.at(games, (i, j), 1)
    games += games.T
    strength = np.ones(MODELS)
    for _ in range(rounds):
        strength = np.maximum(wins, 1e-6) / np.sum(games / (strength[:, None] + strength), axis=1)
        strength /= np.exp(np.mean(np.log(strength)))                  # only ratios matter: fix the scale
    return 400 * np.log10(strength)                                    # in Elo points, mean 0


def kendall(a, b):
    i, j = np.triu_indices(len(a), 1)
    return np.mean(np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]))


# --- compute ------------------------------------------------------------
votes = collect_votes()
history = online_elo(votes)
elo, truth = history[-1] - history[-1].mean(), TRUE - TRUE.mean()      # ratings have no zero: compare with the mean
bt = bradley_terry(votes)
resampled = [bradley_terry(votes[rng.integers(0, VOTES, VOTES)]) for _ in range(BOOTSTRAPS)]
low, high = np.quantile(resampled, [0.025, 0.975], axis=0)
best_rank = [1 + np.sum(low > high[m]) for m in range(MODELS)]         # models that are surely better
worst_rank = [MODELS - np.sum(high < low[m]) for m in range(MODELS)]   # models that are surely worse

shuffled = online_elo(rng.permutation(votes))[-1]                      # the same votes in another order
moved = np.max(abs(shuffled - history[-1]))

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 8), layout="constrained")
if LATE_ARRIVAL:
    history[:VOTES // 2, 0] = np.nan                                   # Orion is not there yet
for m in range(MODELS):
    top.plot(np.arange(1, VOTES + 1, 20), history[::20, m], lw=2 if m < 2 else 1.2, label=f"{NAMES[m]} (true {TRUE[m]})")
top.set(title=f"online Elo, K = {K}", xlabel="votes collected", ylabel="rating", xlim=(0, VOTES))
top.legend(loc="center left", bbox_to_anchor=(1, 0.5))

x = np.arange(MODELS)
bottom.plot(x - 0.15, truth, "o", color="k", mfc="white", ms=9, mew=1.8, label="true rating")
bottom.plot(x - 0.15, elo, "x", color="C1", ms=8, mew=2.2, label="online Elo (final)")
bottom.errorbar(x + 0.15, bt, [np.maximum(bt - low, 0), np.maximum(high - bt, 0)], fmt="o", color="C0", capsize=4,
                label="Bradley-Terry, 95% bootstrap interval")
bottom.set_xticks(x, [f"{n}\nrank {a}-{b}" for n, a, b in zip(NAMES, best_rank, worst_rank)])
bottom.set(title="final leaderboard", ylabel="rating minus the mean (Elo points)")
bottom.legend()

print(f"{'':<34}{'online Elo':>11}{'Bradley-Terry':>15}")
print(f"{'Kendall tau with the true order':<34}{kendall(elo, TRUE):>11.2f}{kendall(bt, TRUE):>15.2f}")
print(f"{'mean error (points)':<34}{np.mean(abs(elo - truth)):>11.1f}{np.mean(abs(bt - truth)):>15.1f}")
print(f"{'Orion: estimate minus truth':<34}{elo[0] - truth[0]:>+11.1f}{bt[0] - truth[0]:>+15.1f}")
print(f"{'largest move after a shuffle':<34}{moved:>11.1f}{'0':>15}")
print(f"95% interval of Orion: +-{(high[0] - low[0]) / 2:.1f} points, rank {best_rank[0]}-{worst_rank[0]}")
plt.show()
