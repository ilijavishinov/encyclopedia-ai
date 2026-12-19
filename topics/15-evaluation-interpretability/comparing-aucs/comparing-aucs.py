"""Comparing AUCs & classifiers.

Scores the same test cases with two models and asks whether B is really better:
DeLong's paired test, the unpaired test, McNemar's test and a paired bootstrap.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2, norm

# --- knobs (same as on the page) ---------------------------------------
AUC_A = 0.80         # true AUC of model A
GAIN = 0.03          # true improvement of B
CORRELATION = 0.7    # between the two models' scores of the same case, 0 .. 0.95
CASES = 500          # size of a test set
TEST_SETS = 300      # how often the whole experiment is repeated
BOOTSTRAPS = 300
SEED = 30
POSITIVE_SHARE = 0.3

# For normal scores that differ by d between the classes, AUC = Phi(d / √2).
D = np.sqrt(2) * norm.ppf(np.minimum(0.995, [AUC_A, AUC_A + GAIN]))


def simulate(rng):
    """Scores of the positives and of the negatives: one row per case, columns = model A, model B."""
    z = rng.normal(size=(CASES, 2))
    z[:, 1] = CORRELATION * z[:, 0] + np.sqrt(1 - CORRELATION**2) * z[:, 1]
    m = round(CASES * POSITIVE_SHARE)
    return z[:m] + D, z[m:]


def share_below(values, x):
    """For each x: the share of `values` below it (a tie counts one half)."""
    values = np.sort(values)
    return (np.searchsorted(values, x, "left") + np.searchsorted(values, x, "right")) / (2 * len(values))


def placements(pos, neg):
    """Per positive: share of negatives it outranks. Per negative: share of positives that outrank it."""
    v10 = np.column_stack([share_below(neg[:, k], pos[:, k]) for k in (0, 1)])
    v01 = np.column_stack([1 - share_below(pos[:, k], neg[:, k]) for k in (0, 1)])
    return v10, v01


def delong(pos, neg):
    """AUCs of both models, and the standard error of their difference with and without the pairing."""
    v10, v01 = placements(pos, neg)
    S = np.cov(v10.T) / len(pos) + np.cov(v01.T) / len(neg)    # 2 x 2 covariance of the two AUCs
    paired = np.sqrt(max(1e-12, S[0, 0] + S[1, 1] - 2 * S[0, 1]))
    return v10.mean(0), paired, np.sqrt(S[0, 0] + S[1, 1])


def mcnemar(pos, neg):
    """Classify with the cut-off halfway between the classes; count cases only one model gets right."""
    right = np.vstack([pos >= D / 2, neg < D / 2])
    only_a = np.sum(right[:, 0] & ~right[:, 1])
    only_b = np.sum(~right[:, 0] & right[:, 1])
    n = only_a + only_b
    statistic = (abs(only_a - only_b) - 1) ** 2 / n if n else 0
    return only_a, only_b, chi2.sf(statistic, df=1)


def bootstrap_interval(pos, neg, rng):
    """Resample cases, never single scores: both scores of a case stay together."""
    differences = []
    for _ in range(BOOTSTRAPS):
        v10, _ = placements(rng.choice(pos, len(pos)), rng.choice(neg, len(neg)))   # draws whole rows
        differences.append(v10[:, 1].mean() - v10[:, 0].mean())
    return np.quantile(differences, [0.025, 0.975])


def p_value(z):
    return 2 * norm.sf(abs(z))


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
pos, neg = simulate(rng)                        # one test set, looked at in detail
aucs, se_paired, se_unpaired = delong(pos, neg)
diff = aucs[1] - aucs[0]
only_a, only_b, p_mcnemar = mcnemar(pos, neg)
boot = bootstrap_interval(pos, neg, rng)

runs = []                                       # the same comparison on many fresh test sets
for _ in range(TEST_SETS):
    sample = simulate(rng)
    both, s_paired, s_unpaired = delong(*sample)
    runs.append(((both[1] - both[0]) / s_paired, (both[1] - both[0]) / s_unpaired, mcnemar(*sample)[2]))
z_paired, z_unpaired, p_mc = np.array(runs).T
rejected = [np.mean(abs(z_paired) > 1.96), np.mean(abs(z_unpaired) > 1.96), np.mean(p_mc < 0.05)]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["roc", "scores"], ["z", "z"]], figsize=(9, 8), layout="constrained")
for k, name in enumerate("AB"):
    cuts = np.sort(np.r_[pos[:, k], neg[:, k]])[::-1]
    fpr, tpr = 1 - share_below(neg[:, k], cuts), 1 - share_below(pos[:, k], cuts)
    ax["roc"].plot(fpr, tpr, label=f"model {name}, AUC {aucs[k]:.3f}")
ax["roc"].plot([0, 1], [0, 1], "--", color="0.7", lw=1)
ax["roc"].set(title="one test set: ROC curves", xlabel="false positive rate", ylabel="true positive rate")
ax["roc"].legend(loc="lower right")
ax["scores"].scatter(*neg[:250].T, s=9, color="0.7", label="negative case")
ax["scores"].scatter(*pos[:120].T, s=9, color="C6", label="positive case")
ax["scores"].set(title="cases that are hard for A are hard for B", xlabel="score of model A",
                 ylabel="score of model B")
ax["scores"].legend(loc="upper left")

bins = np.linspace(-4, 8, 31)
ax["z"].axvspan(-4, -1.96, color="k", alpha=0.07)
ax["z"].axvspan(1.96, 8, color="k", alpha=0.07, label="rejection region |z| > 1.96")
ax["z"].hist(z_unpaired, bins, color="C1", alpha=0.6, label=f"unpaired z: rejects {rejected[1]:.0%}")
ax["z"].hist(z_paired, bins, color="C0", alpha=0.6, label=f"paired DeLong z: rejects {rejected[0]:.0%}")
ax["z"].set(title=f"the same comparison on {TEST_SETS} fresh test sets", xlabel="z statistic of B − A",
            ylabel="test sets", xlim=(-4, 8))
ax["z"].legend()

print(f"one test set: AUC of A {aucs[0]:.3f}, of B {aucs[1]:.3f}, difference {diff:.3f}")
print(f"  DeLong, paired      SE {se_paired:.3f}   p = {p_value(diff / se_paired):.3f}")
print(f"  unpaired            SE {se_unpaired:.3f}   p = {p_value(diff / se_unpaired):.3f}")
print(f"  McNemar             only A right {only_a}, only B right {only_b}   p = {p_mcnemar:.3f}")
print(f"  DeLong 95% CI       {diff - 1.96 * se_paired:.3f} .. {diff + 1.96 * se_paired:.3f}")
print(f"  bootstrap 95% CI    {boot[0]:.3f} .. {boot[1]:.3f}")
print(f"{TEST_SETS} test sets, share that detects a difference:")
print(f"  paired {rejected[0]:.0%}, unpaired {rejected[1]:.0%}, McNemar {rejected[2]:.0%}")
plt.show()
