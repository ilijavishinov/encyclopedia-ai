"""Contextual bandits: LinUCB and off-policy evaluation.

A news page learns from clicks which article to show to which visitor. Compares
four learners, and checks a learned policy with an old log (IPS).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SHOW = "LinUCB"        # learner drawn on the map: any key of LEARNERS
VISITORS_SHOWN = 300   # the map is drawn after this many visitors (at most T)
CURIOSITY = 1.0        # alpha; epsilon-greedy explores with probability alpha / 10
TASTES = 1.0           # how much tastes differ: 0 = everybody is alike, 1 = strongly
T, RUNS = 3000, 12
SEED = 1

LEARNERS = {"LinUCB": "C6", "Thompson sampling": "C2", "epsilon-greedy": "C3", "UCB without context": "C7"}
ARTICLES, COLORS = ["sport", "politics", "science", "celebrities"], ["C0", "C1", "C2", "C4"]
TRUE_WEIGHTS = np.array([[0.30, -0.3, 0.2], [0.32, 0.3, -0.25], [0.28, 0.15, 0.35], [0.34, -0.25, -0.3]])
TRUE_WEIGHTS[:, 1:] *= TASTES


def features(age, hour):
    """Both inputs lie between 0 and 1. The first feature is a constant."""
    return np.stack([np.ones_like(age), age - 0.5, hour - 0.5], -1)


def simulate(learner, rng, snapshot_at=None):
    """Serve T visitors. Returns the clicks lost against the best choice, and the weights at the snapshot."""
    inverse = np.tile(np.eye(3), (4, 1, 1))            # inverse of A = I + sum of x x' for every article
    clicks, weights = np.zeros((4, 3)), np.zeros((4, 3))
    lost, shown, snapshot = np.zeros(T), np.zeros(4, int), None
    visitors, luck = features(*rng.random((2, T))), rng.random((T, 2))
    use = np.array([1, 0, 0]) if learner == "UCB without context" else np.ones(3)
    for t, full in enumerate(visitors):
        if t == snapshot_at:
            snapshot = weights.copy(), shown.copy()
        x = full * use
        predicted = weights @ x
        spread = 0.5 * np.sqrt(np.maximum(inverse @ x @ x, 0))      # 0.5 = typical noise of one click
        if learner == "epsilon-greedy":
            score = predicted + 1e-6 * rng.random(4)
            a = rng.integers(4) if luck[t, 0] < CURIOSITY / 10 else score.argmax()
        elif learner == "Thompson sampling":
            a = (predicted + CURIOSITY * spread * rng.normal(size=4)).argmax()
        else:
            a = (predicted + CURIOSITY * spread).argmax()
        chance = TRUE_WEIGHTS @ full
        reward = luck[t, 1] < chance[a]
        lost[t], shown[a] = chance.max() - chance[a], shown[a] + 1
        u = inverse[a] @ x                                         # add one visitor to the ridge regression
        inverse[a] -= np.outer(u, u) / (1 + u @ x)
        clicks[a] += reward * x
        weights[a] = inverse[a] @ clicks[a]
    return lost.cumsum(), snapshot or (weights, shown)


# --- compute ------------------------------------------------------------
curves = {name: np.mean([simulate(name, np.random.default_rng([SEED, r]))[0] for r in range(RUNS)], 0)
          for name in LEARNERS}
_, (weights, shown) = simulate(SHOW, np.random.default_rng([SEED, 99]), VISITORS_SHOWN)

g = (np.arange(100) + 0.5) / 100
X = features(*np.meshgrid(g, g))
truth = X @ TRUE_WEIGHTS.T                                          # true click rates on a grid of visitors
choice = (X @ weights.T).argmax(-1)
value = np.take_along_axis(truth, choice[..., None], -1).mean()

# off-policy evaluation: the old system showed random articles, so every article had probability 1/4
rng = np.random.default_rng([SEED, 500])
old_x = features(*rng.random((2, 4000)))
old_article = rng.integers(4, size=4000)
old_click = rng.random(4000) < (old_x @ TRUE_WEIGHTS.T)[np.arange(4000), old_article]
would_show = (old_x @ weights.T).argmax(1)
ips = np.mean((would_show == old_article) / 0.25 * old_click)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1, 1.4], layout="constrained")
for a, (name, color) in enumerate(zip(ARTICLES, COLORS)):
    left.contourf(g, g, choice == a, levels=[0.5, 1.5], colors=[color], alpha=0.4)
    left.plot([], [], "s", color=color, alpha=0.6, label=f"{name} (shown {shown[a]}×)")
    left.contour(g, g, truth.argmax(-1) == a, levels=[0.5], colors="k", linewidths=1.2)
left.set(title=f"{SHOW} after {VISITORS_SHOWN} visitors: preferred article\n(black lines: true borders)",
         xlabel="young → old", ylabel="morning → evening", xticks=[], yticks=[])
left.grid(False)
left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncols=2)
for name, curve in curves.items():
    right.plot(curve, color=LEARNERS[name], lw=2.2, label=name)
right.set(title=f"clicks lost compared with the best choice (mean of {RUNS} runs)", xlabel="visitors")
right.legend()

print(f"click rate, best personal choice   {truth.max(-1).mean():.1%}")
print(f"click rate, best single article    {truth.mean((0, 1)).max():.1%}")
print(f"{SHOW} after {VISITORS_SHOWN} visitors:")
print(f"  right article for                {np.mean(choice == truth.argmax(-1)):.0%} of all visitors")
print(f"  true click rate of its policy    {value:.1%}")
print(f"  IPS estimate from the old log    {ips:.1%}")
print(f"clicks lost after {T} visitors:")
for name, curve in curves.items():
    print(f"  {name:<30}{curve[-1]:>8.0f}")
plt.show()
