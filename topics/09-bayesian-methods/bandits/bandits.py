"""Multi-armed bandits: explore or exploit?

Three strategies (epsilon-greedy, UCB1, Thompson sampling) pull the same slot machines. Several
independent games run side by side, so the average regret is visible and not only one lucky run.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

# --- knobs (same as on the page) ---------------------------------------
ARMS = [0.30, 0.50, 0.55, 0.40]  # true payout probability of each arm
EPSILON = 0.1      # how often epsilon-greedy pulls a random arm, 0 to 0.5
PULLS = 20000      # pulls per game (the page stops at 20000)
GAMES = 20         # independent games per strategy (the page plays one)
SEED = 1

arms = np.array(ARMS)
K, best = len(arms), arms.max()
rng = np.random.default_rng(SEED)


# Every strategy sees only the number of pulls n and of wins s per arm, with shape (games, arms).
def epsilon_greedy(n, s, t):
    average = np.where(n > 0, s / np.maximum(n, 1), 1.0)  # an untried arm counts as perfect
    average += 1e-9 * rng.random(n.shape)                 # break ties at random
    explore = rng.random(len(n)) < EPSILON
    return np.where(explore, rng.integers(K, size=len(n)), average.argmax(1))


def ucb1(n, s, t):
    tried = np.maximum(n, 1)
    bonus = np.sqrt(2 * np.log(t + 1) / tried)            # large for arms that were rarely pulled
    return np.where(n > 0, s / tried + bonus, np.inf).argmax(1)


def thompson(n, s, t):
    return rng.beta(1 + s, 1 + n - s).argmax(1)           # one plausible payout per arm


def play(choose):
    """Returns the regret of every game after every pull, and the final counts n and s."""
    n, s = np.zeros((GAMES, K)), np.zeros((GAMES, K))
    regret, game = np.zeros((PULLS + 1, GAMES)), np.arange(GAMES)
    for t in range(1, PULLS + 1):
        arm = choose(n, s, t)
        n[game, arm] += 1
        s[game, arm] += rng.random(GAMES) < arms[arm]
        regret[t] = regret[t - 1] + best - arms[arm]      # expected loss compared with the best arm
    return regret, n, s


strategies = {"ε-greedy": epsilon_greedy, "UCB1": ucb1, "Thompson": thompson}
results = {name: play(choose) for name, choose in strategies.items()}

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 7.5), height_ratios=[1.3, 1], layout="constrained")
shown = np.linspace(0, PULLS, min(PULLS, 600) + 1).astype(int)
for (name, (regret, _, _)), color in zip(results.items(), ["C7", "C6", "C5"]):
    top.plot(shown, regret[shown], color=color, lw=0.6, alpha=0.3)
    top.plot(shown, regret[shown].mean(1), color=color, lw=2.8, label=name)
top.set(title=f"cumulative regret (thick = average of {GAMES} games, thin = single games)", xlabel="pulls t",
        ylabel="regret", xlim=(0, PULLS),
        ylim=(0, 1.6 * max(np.median(r[-1]) for r, _, _ in results.values()) + 1))
top.legend(loc="upper left")

_, n, s = results["Thompson"]
x = np.linspace(0.002, 0.998, 1000)
peak = 3.0
for k in range(K):
    density = beta.pdf(x, 1 + s[0, k], 1 + n[0, k] - s[0, k])
    peak = max(peak, density.max())
    bottom.plot(x, density, color=f"C{k}", label=f"arm {k + 1}: pulled {n[0, k]:.0f} times")
    bottom.axvline(arms[k], color=f"C{k}", ls=":", lw=1.2)
bottom.set(title="what Thompson sampling believes after the first game (dotted = true payout)",
           xlabel="payout probability μ", ylabel="posterior density", xlim=(0, 1),
           ylim=(0, 1.08 * min(peak, 80)))
bottom.legend(loc="upper left")

print(f"after {PULLS} pulls, {GAMES} games        regret: median (middle half)      best-arm share: median")
for name, (regret, n, _) in results.items():
    q1, q2, q3 = np.percentile(regret[-1], [25, 50, 75])
    share = np.median(n[:, arms.argmax()]) / PULLS
    print(f"  {name:<32}  {q2:6.0f}   ({q1:.0f} to {q3:.0f})".ljust(68) + f"{share:.0%}")
plt.show()
