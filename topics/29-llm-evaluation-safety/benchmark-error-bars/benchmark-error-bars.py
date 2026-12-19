"""Benchmark statistics and error bars.

Reruns the same benchmark thousands of times with fresh questions, to check which
standard errors tell the truth: naive or clustered, two separate bars or paired.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
QUESTIONS = 500     # benchmark size n
CLUSTER_SIZE = 5    # questions that share a passage, repository or template
CORRELATION = 0.5   # correlation of the difficulty within a cluster
GAP = 3.0           # true accuracy gap B - A in points
RERUNS = 2000
SEED = 5

SKILL_A, DIFFICULTY_EFFECT = 0.4, 3.0
rng = np.random.default_rng(SEED)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def true_accuracy(skill):
    """Average over the universe of questions, difficulty ~ N(0, 1)."""
    d = np.linspace(-5, 5, 101)
    weight = np.exp(-d**2 / 2)
    return sigmoid(skill - DIFFICULTY_EFFECT * d) @ weight / weight.sum()


def run_evals(skill_b, runs):
    """0/1 scores of both models on fresh questions, one row per rerun of the whole benchmark."""
    cluster = np.arange(QUESTIONS) // CLUSTER_SIZE
    shared = rng.normal(size=(runs, cluster[-1] + 1))[:, cluster]
    own = rng.normal(size=(runs, QUESTIONS))
    difficulty = np.sqrt(CORRELATION) * shared + np.sqrt(1 - CORRELATION) * own      # variance 1
    a = rng.random(own.shape) < sigmoid(SKILL_A - DIFFICULTY_EFFECT * difficulty)
    b = rng.random(own.shape) < sigmoid(skill_b - DIFFICULTY_EFFECT * difficulty)
    return a.astype(float), b.astype(float)


def naive_se(scores):
    """sqrt(p (1 - p) / n): assumes independent questions."""
    p = scores.mean(axis=1)
    return np.sqrt(p * (1 - p) / scores.shape[1])


def clustered_se(values):
    """Add up the residuals inside each cluster first, then square."""
    residuals = values - values.mean(axis=1, keepdims=True)
    cluster_sums = np.add.reduceat(residuals, np.arange(0, values.shape[1], CLUSTER_SIZE), axis=1)
    return np.sqrt((cluster_sums**2).sum(axis=1)) / values.shape[1]


# --- rerun the eval many times ------------------------------------------
true_a = true_accuracy(SKILL_A)
skill_b = brentq(lambda s: true_accuracy(s) - true_a - GAP / 100, SKILL_A - 0.1, SKILL_A + 4)
true_b = true_accuracy(skill_b)

batches = []                                     # 100 reruns at a time, to save memory
for _ in range(RERUNS // 100):
    a, b = run_evals(skill_b, 100)
    batches.append([a.mean(axis=1), (b - a).mean(axis=1), naive_se(a), clustered_se(a),
                    np.hypot(naive_se(a), naive_se(b)), clustered_se(b - a), (b - a).var(axis=1)])
score_a, gap, se_naive, se_cluster, se_two_bars, se_paired, var_d = np.concatenate(batches, axis=1)


def coverage(se):
    """Share of the 95% intervals that contain the true accuracy of A."""
    return (abs(score_a - true_a) <= 1.96 * se).mean()


def power(se):
    """Share of the reruns that find B significantly better."""
    return (gap > 1.96 * se).mean()


# --- draw ---------------------------------------------------------------
fig, (top, ax) = plt.subplots(2, 1, figsize=(8.5, 8.5), height_ratios=[1.3, 1], layout="constrained")
for shift, se, color, label in [(0.2, se_two_bars, "C3", "95% CI from two separate error bars"),
                                (-0.2, se_paired, "C0", "95% CI, paired + clustered")]:
    misses = abs(gap[:24] - (true_b - true_a)) > 1.96 * se[:24]
    top.errorbar(100 * gap[:24], np.arange(24) + shift, xerr=196 * se[:24], fmt="none", lw=2.5,
                 ecolor=np.where(misses, "C7", color))
    top.plot([], [], color=color, lw=2.5, label=label)
top.plot([], [], color="C7", lw=2.5, label="interval misses the true gap")
top.plot(100 * gap[:24], np.arange(24), "k.", ms=5)
top.axvline(0, color="0.6", lw=1.5)
top.axvline(100 * (true_b - true_a), color="k", ls="--", lw=1.2, label="true gap")
top.set(title="24 reruns of the comparison", xlabel="measured gap B - A (points)", ylabel="rerun", yticks=[])
top.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncols=2)

step = 1 / QUESTIONS                              # scores are multiples of 1/n, so bins should be too
step *= max(1, round(0.3 * score_a.std() / step))
bins = np.arange(score_a.min() - 0.5 / QUESTIONS, score_a.max() + step, step)
ax.hist(100 * score_a, 100 * bins, density=True, color="C0", alpha=0.3,
        label=f"score over {len(score_a)} reruns")
x = 100 * true_a + np.linspace(-450, 450, 301) * max(se_cluster.mean(), se_naive.mean())
for se, color, style, name in [(se_naive, "C3", "--", "naive"), (se_cluster, "C0", "-", "clustered")]:
    ax.plot(x, norm.pdf(x, 100 * true_a, 100 * se.mean()), color=color, ls=style,
            label=f"predicted by the {name} SE")
ax.axvline(100 * true_a, color="k", ls="--", lw=1.2)
ax.set(title="how much the score of model A really varies", xlabel="measured accuracy of A (%)",
       ylabel="density", yticks=[])
ax.legend(loc="upper left")

print(f"true accuracy A / B         {true_a:.1%} / {true_b:.1%}")
print(f"actual SD of A's score      {100 * score_a.std():.2f} points")
print(f"naive / clustered SE        {100 * se_naive.mean():.2f} / {100 * se_cluster.mean():.2f} points")
print(f"95% CI coverage             {coverage(se_naive):.0%} / {coverage(se_cluster):.0%}")
print(f"SE of the gap               two bars {100 * se_two_bars.mean():.2f}, "
      f"paired {100 * se_paired.mean():.2f} points")
print(f"power to detect the gap     two bars {power(se_two_bars):.0%}, paired {power(se_paired):.0%}")
if GAP > 0:
    needed = (norm.ppf(0.975) + norm.ppf(0.8)) ** 2 * var_d.mean() / (GAP / 100) ** 2
    print(f"questions for 80% power     about {needed:,.0f}  (variance of the difference {var_d.mean():.2f})")
plt.show()
