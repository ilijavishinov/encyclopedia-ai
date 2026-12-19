"""Self-correcting RAG: grade the passages, then decide what to do with them.

Computes exactly how often a RAG system is right when a grader with two thresholds sends
doubtful questions to the web (CRAG), and when the best-graded of K answers is kept (Self-RAG).
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
RELEVANT = 0.6      # share of retrieved passages that are relevant
QUALITY = 1.8       # grader: distance between the two bell curves of scores
WEB = 0.65          # accuracy when only the web is used
THRESHOLDS = "best" # "best" or a pair such as (-0.7, 0.8)

# assumed answer accuracy with a good passage, a misleading one, and with both sources
GOOD, BAD = 0.92, 0.15
BOTH_GOOD, BOTH_BAD = 0.88, 0.70 * WEB
ACTIONS = ["search the web", "use both", "use passages"]
SEED = 5

good, bad = norm(QUALITY / 2), norm(-QUALITY / 2)     # scores of relevant and misleading passages


def accuracy(lower, upper):
    """Exact share of right answers and of questions that reach the web."""
    g = np.diff([0, good.cdf(lower), good.cdf(upper), 1]) * RELEVANT          # below, between, above
    b = np.diff([0, bad.cdf(lower), bad.cdf(upper), 1]) * (1 - RELEVANT)
    right = g @ [WEB, BOTH_GOOD, GOOD] + b @ [WEB, BOTH_BAD, BAD]
    return right, 1 - g[2] - b[2], b[2]


def best_thresholds():
    """At every score take the action with the highest expected accuracy."""
    s = np.linspace(-4.5, 4.5, 2001)
    p = expit(logit(RELEVANT) + QUALITY * s)          # chance that the passage is relevant, given its grade
    value = np.array([np.full_like(s, WEB), p * BOTH_GOOD + (1 - p) * BOTH_BAD, p * GOOD + (1 - p) * BAD])
    action = value.argmax(0)
    lower = s[action > 0][0] if (action > 0).any() else 4.5
    upper = s[action == 2][0] if (action == 2).any() else 4.5
    return min(lower, upper), upper


def keep_best(n):
    """n passages, one answer each: how often does the highest grade belong to a relevant passage?"""
    s = np.linspace(-7, 7, 2001)
    others_lower = RELEVANT * good.cdf(s) + (1 - RELEVANT) * bad.cdf(s)
    p = np.trapezoid(n * RELEVANT * good.pdf(s) * others_lower ** (n - 1), s)
    return p * GOOD + (1 - p) * BAD


# --- compute ------------------------------------------------------------
lower, upper = best_thresholds() if THRESHOLDS == "best" else THRESHOLDS
right, web_share, fooled = accuracy(lower, upper)
plain = accuracy(-9, -9)[0]
single = np.array([accuracy(t, t)[:2] for t in np.linspace(-5, 5, 101)])     # only one threshold
n_answers = np.arange(1, 11)
kept = np.array([keep_best(n) for n in n_answers])
perfect = GOOD - (GOOD - BAD) * (1 - RELEVANT) ** n_answers

# 140 simulated questions for the dots
rng = np.random.default_rng(SEED)
is_good = rng.random(140) < RELEVANT
grade = rng.normal(np.where(is_good, QUALITY / 2, -QUALITY / 2))
chance = np.select([grade < lower, grade > upper], [WEB, np.where(is_good, GOOD, BAD)],
                   np.where(is_good, BOTH_GOOD, BOTH_BAD))
is_right = rng.random(140) < chance

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["scores", "scores"], ["web", "keep"]], figsize=(9, 7.5), layout="constrained")
s = np.linspace(-4.5, 4.5, 400)
for curve, share, color, name in [(good, RELEVANT, "C2", "relevant"),
                                  (bad, 1 - RELEVANT, "C7", "misleading")]:
    ax["scores"].fill_between(s, share * curve.pdf(s), color=color, alpha=0.3, label=f"{name} passages")
    for flag, marker in [(True, "o"), (False, "x")]:
        pick = (is_good == (name == "relevant")) & (is_right == flag)
        height = -0.03 - 0.12 * rng.random(pick.sum())
        ax["scores"].scatter(grade[pick], height, s=18, marker=marker, color=color)
edges = np.clip([-4.5, lower, upper, 4.5], -4.5, 4.5)
for a, b, name, color in zip(edges, edges[1:], ACTIONS, ["C3", "C6", "C0"]):
    ax["scores"].axvspan(a, b, color=color, alpha=0.08)
    if b - a > 0.8:
        ax["scores"].text((a + b) / 2, 0.33, name, ha="center", color=color, weight="bold")
ax["scores"].vlines([lower, upper], -0.17, 0.36, color="k")
ax["scores"].set(xlabel="grade (dots: answer right, crosses: wrong)", yticks=[],
                 xlim=(-4.5, 4.5), ylim=(-0.17, 0.36))
ax["scores"].legend(loc="upper left", bbox_to_anchor=(0, 0.9))

ax["web"].plot(single[:, 1], single[:, 0], label="one threshold")
ax["web"].plot([0, 1], [plain, WEB], "--", color="0.6", label="useless grader")
ax["web"].plot(web_share, right, "o", ms=9, color="C1", label="two thresholds")
ax["web"].set(title="correct with web search", xlabel="sent to the web", ylabel="answers right", ylim=(0, 1))
ax["web"].legend(loc="lower right")
ax["keep"].plot(n_answers, kept, "o-", color="C6", label="this grader")
ax["keep"].plot(n_answers, perfect, "--", color="0.6", label="perfect grader")
ax["keep"].set(title="keep the best-graded of K answers", xlabel="passages K", ylim=(0, 1), xticks=n_answers)
ax["keep"].legend(loc="lower right")

print(f"plain RAG                  {plain:.1%}")
print(f"always web                 {WEB:.1%}")
print(f"thresholds {lower:5.2f}, {upper:5.2f}   {right:.1%}, {web_share:.0%} of the questions use the web")
print(f"misleading passages used   {fooled:.1%} of all questions (plain RAG: {1 - RELEVANT:.1%})")
print(f"best of 5 answers          {kept[4]:.1%} (perfect grader: {perfect[4]:.1%})")
plt.show()
