"""Inter-annotator agreement & label noise.

Simulates several imperfect annotators, measures how well they agree (Fleiss'
kappa, Krippendorff's alpha) and combines their votes (majority, Dawid-Skene).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# --- knobs (same as on the page) ---------------------------------------
ACCURACY = 0.75        # average annotator accuracy, 0.4 .. 0.99
CATEGORIES = 3         # 2 .. 5
ANNOTATORS = 5         # annotators per item, 2 .. 10
MAJORITY_SHARE = 0.5   # share of the most common category
SPAMMER = False        # True: annotator 1 answers at random
ITEMS = 400
SEED = 1
MAX_ANNOTATORS = 10
SKILL = np.array([0.04, -0.03, 0.02, -0.05, 0.03, -0.01, 0.05, -0.04, 0.01, -0.02])  # they differ a little


def simulate(rng):
    """True categories, and one row of labels per annotator."""
    share = max(MAJORITY_SHARE, 1 / CATEGORIES)
    prior = np.r_[share, np.full(CATEGORIES - 1, (1 - share) / (CATEGORIES - 1))]
    truth = rng.choice(CATEGORIES, ITEMS, p=prior)
    # a mistake is any of the other categories with equal probability
    wrong = (truth + rng.integers(1, CATEGORIES, (MAX_ANNOTATORS, ITEMS))) % CATEGORIES
    labels = np.where(rng.random(wrong.shape) < true_accuracy()[:, None], truth, wrong)
    if SPAMMER:
        labels[0] = rng.integers(CATEGORIES, size=ITEMS)
    return truth, labels


def true_accuracy():
    accuracy = np.clip(ACCURACY + SKILL, 0.3, 0.995)
    if SPAMMER:
        accuracy[0] = 1 / CATEGORIES
    return accuracy


def count(labels):
    """counts[i, k] = annotators who put item i in category k."""
    return (labels[:, :, None] == np.arange(CATEGORIES)).sum(0)


def agreement(counts):
    """Share of agreeing annotator pairs, Fleiss' kappa, Krippendorff's alpha (nominal categories)."""
    r, n = counts[0].sum(), counts.sum()
    observed = np.mean((counts * (counts - 1)).sum(1) / (r * (r - 1)))
    share = counts.sum(0) / n
    kappa = (observed - share @ share) / (1 - share @ share)
    coincidence = counts.T @ counts / (r - 1)              # only the cells off the diagonal are used
    expected = np.outer(counts.sum(0), counts.sum(0))
    off = ~np.eye(CATEGORIES, dtype=bool)
    alpha = 1 - (n - 1) * coincidence[off].sum() / expected[off].sum()
    return observed, kappa, alpha


def majority_vote(counts, rng):
    """Most frequent label; adding less than one random vote breaks ties."""
    return np.argmax(counts + 0.5 * rng.random(counts.shape), axis=1)


def dawid_skene(labels, steps=25):
    """EM with one accuracy per annotator. Returns the combined labels and the estimated accuracies."""
    votes = labels[:, :, None] == np.arange(CATEGORIES)    # annotator x item x category
    posterior = (votes.sum(0) + 0.01) / (len(labels) + 0.01 * CATEGORIES)
    for _ in range(steps):
        # M-step: how often does each annotator agree with the current belief? How common is each category?
        accuracy = np.clip((votes * posterior).sum(2).mean(1), 0.02, 0.98)
        prior = posterior.mean(0) + 1e-6
        # E-step: every annotator votes with a weight that depends on the estimated accuracy
        log_vote = np.where(votes, np.log(accuracy)[:, None, None],
                            np.log((1 - accuracy) / (CATEGORIES - 1))[:, None, None])
        log_p = np.log(prior) + log_vote.sum(0)
        posterior = np.exp(log_p - log_p.max(1, keepdims=True))
        posterior /= posterior.sum(1, keepdims=True)
    return posterior.argmax(1), accuracy


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
truth, labels = simulate(rng)
team_sizes = np.arange(1, MAX_ANNOTATORS + 1)
by_vote = [np.mean(majority_vote(count(labels[:r]), rng) == truth) for r in team_sizes]
by_em = [np.mean(dawid_skene(labels[:r])[0] == truth) for r in team_sizes]

team = labels[:ANNOTATORS]
observed, kappa, alpha = agreement(count(team))
voted = majority_vote(count(team), rng)
combined, estimated = dawid_skene(team)
single = np.mean(team == truth)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.5), layout="constrained")
palette = ["C0", "C1", "C2", "C6", "C4"][:CATEGORIES]
show = 40
rows = np.vstack([truth, voted, team])[:, :show]
names = ["truth", "majority vote"] + [f"annotator {a + 1}" for a in range(ANNOTATORS)]
if SPAMMER:
    names[2] = "1 (spammer)"
top.imshow(rows, cmap=ListedColormap(palette), vmin=0, vmax=CATEGORIES - 1, aspect="auto", alpha=0.85)
row, item = np.nonzero(rows != truth[:show])
top.plot(item, row, "kx", ms=5, label="disagrees with the truth")
top.set_yticks(range(len(names)), names)
top.set_xticks(np.arange(show + 1) - 0.5, minor=True)
top.set_yticks(np.arange(len(names) + 1) - 0.5, minor=True)
top.grid(False)
top.grid(which="minor", color="white", lw=1.5)
top.tick_params(which="both", length=0)
top.spines[:].set_visible(False)
top.set(title=f"labels of the first {show} items", xticks=[])
handles = [Patch(color=c, label=f"category {'ABCDE'[k]}") for k, c in enumerate(palette)]
top.legend(handles=handles + top.get_legend_handles_labels()[0], loc="upper center",
           bbox_to_anchor=(0.5, -0.01), ncols=6)

bottom.plot(team_sizes, by_vote, "o-", color="C0", label="majority vote")
bottom.plot(team_sizes, by_em, "o-", color="C2", label="Dawid-Skene (weights the annotators)")
bottom.axhline(true_accuracy()[:ANNOTATORS].mean(), color="0.6", ls="--", label="average single annotator")
bottom.axvline(ANNOTATORS, color="k", ls=":", lw=1.2)
bottom.set(title="more annotators, better labels", xlabel="annotators per item",
           ylabel="accuracy of the labels",
           xticks=team_sizes)
bottom.legend(loc="center right")

print(f"pairwise agreement        {observed:.3f}")
print(f"Fleiss' kappa             {kappa:.3f}")
print(f"Krippendorff's alpha      {alpha:.3f}")
print(f"single annotator          {single:.1%} correct")
print(f"majority vote             {np.mean(voted == truth):.1%}")
print(f"Dawid-Skene               {np.mean(combined == truth):.1%}")
print(f"accuracy of annotator 1   estimated {estimated[0]:.2f}, true {true_accuracy()[0]:.2f}")
plt.show()
