"""Judge biases: position, verbosity and self-preference, and how to remove them.

A toy LLM judge with three built-in biases compares six models with a baseline. The script
measures how far the win rates are off and what swapping, length control and a jury repair.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
POSITION_BIAS = 0.6    # bonus for the answer shown first, in log-odds (0-1.5)
VERBOSITY_BIAS = 0.8   # bonus per unit of log length ratio (0-1.5)
SELF_PREFERENCE = 0.6  # bonus for answers of the judge's own family (0-1.5)
MITIGATION = "none"    # none, swap, length control, jury (each one includes the previous ones)
SEED = 2
PROMPTS = 300

#          name              quality edge, typical log length ratio, family
MODELS = [("Terse-Pro",        0.70, -0.5, "X"),
          ("Balanced",         0.45,  0.0, "Y"),
          ("Judge's sibling",  0.25,  0.2, "J"),
          ("Chatty",          -0.05,  0.8, "Z"),
          ("Rambler",         -0.30,  1.2, "Z"),
          ("Short-Weak",      -0.60, -0.3, "X")]
names, edge, verbosity, family = zip(*MODELS)
SHARPNESS = 2.2        # how clearly the judge sees a difference in quality

rng = np.random.default_rng(SEED)
quality = np.array(edge)[:, None] + rng.normal(size=(6, PROMPTS))               # model's answer minus baseline's
length = np.array(verbosity)[:, None] + rng.normal(0, 0.35, (6, PROMPTS))       # log(length / baseline length)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def judge(shown_first, judge_family="J"):
    """Probability that the judge prefers the model's answer over the baseline's (6 models x 300 prompts)."""
    own = np.array([f == judge_family for f in family])[:, None]
    return sigmoid(SHARPNESS * quality + POSITION_BIAS * (1 if shown_first else -1)
                   + VERBOSITY_BIAS * length + SELF_PREFERENCE * own)


def swap_and_average(judge_family="J"):
    """Ask twice, once in each order: the position bonus pushes up once and down once."""
    return (judge(True, judge_family) + judge(False, judge_family)) / 2


def length_controlled(verdicts):
    """Fit logit(win) = strength[model] + slope * length. The strength is the win rate at equal length."""
    one_hot = np.repeat(np.eye(6), PROMPTS, axis=0)
    X, y = np.c_[one_hot, length.ravel()], verdicts.ravel()
    w = np.zeros(7)
    for _ in range(25):                                 # Newton's method for logistic regression
        p = sigmoid(X @ w)
        w += np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]), X.T @ (y - p))
    return sigmoid(w[:6]), w[6]


def measure(mitigation):
    """Win rates under one protocol: returns them, the raw verdicts and the fitted length slope."""
    if mitigation == "none":
        verdicts = judge(shown_first=True)              # the candidate is always shown first
    elif mitigation == "jury":
        verdicts = np.mean([swap_and_average(f) for f in "JXY"], axis=0)
    else:
        verdicts = swap_and_average()
    if mitigation in ("length control", "jury"):
        win_rates, slope = length_controlled(verdicts)
        return win_rates, verdicts, slope
    return verdicts.mean(axis=1), verdicts, np.nan


def kendall(a, b):
    i, j = np.triu_indices(len(a), 1)
    return np.mean(np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]))


# --- compute ------------------------------------------------------------
fair_verdicts = sigmoid(SHARPNESS * quality)            # the same judge without any bias
truth = fair_verdicts.mean(axis=1)
measured, verdicts, _ = measure(MITIGATION)
first_shown = np.mean((judge(True) + 1 - judge(False)) / 2)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 7.5), height_ratios=[1.2, 1], layout="constrained")
order = np.argsort(-truth)
rank = 1 + np.argsort(np.argsort(-measured))
for row, m in enumerate(order):
    top.plot([truth[m], measured[m]], [row, row], color="C0", lw=3, alpha=0.4)
    top.annotate(f"#{rank[m]}", (max(truth[m], measured[m]), row), (10, 0), textcoords="offset points", va="center")
top.plot(truth[order], range(6), "o", color="k", mfc="white", ms=9, mew=2, label="an unbiased judge would say")
top.plot(measured[order], range(6), "o", color="C0", ms=8, label="the biased judge says (with its rank)")
top.axvline(0.5, color="0.5", lw=1)
top.set_yticks(range(6), [names[m] for m in order])
top.set(title=f"win rates against the baseline, mitigation: {MITIGATION}", xlabel="win rate",
        xlim=(0.1, 1), ylim=(5.6, -0.6))
top.legend(loc="lower right")

edges = np.linspace(-1.2, 2, 10)
bin_of = np.digitize(length, edges) - 1
middle = np.array([b for b in range(9) if np.sum(bin_of == b) >= 15])           # skip nearly empty bins
x = np.exp(edges[middle] + (edges[1] - edges[0]) / 2)
for v, style, label in [(verdicts, "C1o-", "judge's verdicts (before length control)"),
                        (fair_verdicts, "k--", "unbiased judge")]:
    bottom.plot(x, [v[bin_of == b].mean() for b in middle], style, label=label)
bottom.axhline(0.5, color="0.5", lw=1)
bottom.set(title="do longer answers win more often?", xlabel="answer length / baseline length (log scale)",
           ylabel="win rate", xscale="log", ylim=(0, 1))
bottom.set_xticks([0.4, 0.6, 1, 1.5, 2.5, 4, 6], ["×0.4", "×0.6", "×1", "×1.5", "×2.5", "×4", "×6"])
bottom.minorticks_off()
bottom.legend()

print(f"verdicts for the answer shown first: {first_shown:.0%} (50% = fair)\n")
print(f"{'mitigation':<16}{'Kendall tau':>12}{'mean error':>12}{'sibling bonus':>15}{'sibling rank':>14}"
      f"{'length slope':>14}{'calls':>7}")
for name, calls in [("none", 1), ("swap", 2), ("length control", 2), ("jury", 6)]:
    w, _, slope = measure(name)
    error, bonus, rank_2 = 100 * np.mean(abs(w - truth)), 100 * (w[2] - truth[2]), 1 + np.sum(w > w[2])
    print(f"{name:<16}{kendall(w, truth):>12.2f}{error:>8.1f} pts{bonus:>+11.1f} pts{rank_2:>14}"
          f"{'-' if np.isnan(slope) else round(slope, 2) + 0.0:>14}{calls:>7}")
plt.show()
