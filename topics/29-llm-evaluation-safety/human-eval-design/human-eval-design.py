"""Human evaluation design: Likert ratings or side-by-side votes?

Simulates raters who compare two systems in both ways, tests the difference, measures
how well the raters agree, and computes how many prompts each design needs.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
GAP = 0.3        # true quality gap A - B, in scale points (0-1)
NOISE = 0.6      # sd of a rater's noise (0.2-1.5)
LENIENCY = 0.6   # sd of the raters' personal generosity (0-1.5)
RATERS = 3       # ratings per item (1-5)
PROMPTS = 100    # prompts in the study (20-400)
SEED = 1         # another seed = another study
POOL = 20        # raters who take part in the study
TIE = 0.25       # side-by-side: a perceived difference below this is called a tie


def run_study(prompts, pool, rng):
    """Likert ratings of A and of B, and side-by-side votes (+1 A, 0 tie, -1 B), each prompts x RATERS."""
    leniency = rng.normal(0, LENIENCY, pool)
    difficulty = rng.normal(0, 0.7, (prompts, 1))          # shared by both answers to a prompt
    quality_a = difficulty + GAP / 2 + rng.normal(0, 0.5, (prompts, 1))
    quality_b = difficulty - GAP / 2 + rng.normal(0, 0.5, (prompts, 1))
    size = (prompts, RATERS)

    def likert(quality):                                   # every rating comes from a random rater
        felt = 3 + quality + leniency[rng.integers(0, pool, size)] + rng.normal(0, NOISE, size)
        return np.clip(np.round(felt), 1, 5)

    ratings_a, ratings_b = likert(quality_a), likert(quality_b)
    felt_gap = quality_a - quality_b + rng.normal(0, NOISE, size)   # same rater sees both: leniency cancels
    votes = np.where(felt_gap > TIE, 1, np.where(felt_gap < -TIE, -1, 0))
    return ratings_a, ratings_b, votes


def paired_p_value(d):
    """Two-sided t-test: is the mean of the per-prompt differences zero?"""
    t = d.mean() / (d.std() / np.sqrt(len(d)))
    return 2 * stats.t.sf(abs(t), len(d) - 1)


def krippendorff_alpha(ratings):
    """1 - (squared disagreement within items) / (squared disagreement between all ratings)."""
    within = 2 * ratings.var(axis=1, ddof=1).mean()
    overall = 2 * ratings.var(ddof=1)
    return 1 - within / overall


def fleiss_kappa(votes):
    """(observed - chance agreement) / (1 - chance agreement), for the three possible votes."""
    r = votes.shape[1]
    counts = np.stack([(votes == v).sum(axis=1) for v in (1, 0, -1)], axis=1)
    observed = np.mean((np.sum(counts**2, axis=1) - r) / (r * (r - 1)))
    chance = np.sum((counts.sum(axis=0) / votes.size) ** 2)
    return (observed - chance) / (1 - chance)


def power(n, d):
    """Chance that a study with n prompts detects A > B (5% level), from many simulated differences d."""
    return stats.norm.cdf(np.sqrt(n) * d.mean() / d.std() - 1.96)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
ratings_a, ratings_b, votes = run_study(PROMPTS, POOL, rng)
p_likert = paired_p_value(ratings_a.mean(axis=1) - ratings_b.mean(axis=1))
p_votes = paired_p_value(votes.mean(axis=1))
share = np.array([(votes == v).mean() for v in (1, 0, -1)])

# the mean and sd of the per-prompt difference decide the power: measure them on a huge simulated study
big_a, big_b, big_votes = run_study(400_000, 2000, np.random.default_rng(0))
designs = {"Likert": (big_a.mean(axis=1) - big_b.mean(axis=1), "C1"),
           "side-by-side": (big_votes.mean(axis=1), "C0")}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["likert", "votes"], ["power", "power"]], figsize=(9, 7.5), width_ratios=[2, 1],
                             layout="constrained")
scale = np.arange(1, 6)
for shift, ratings, color, name in [(-0.18, ratings_a, "C0", "system A (better)"),
                                    (0.18, ratings_b, "C1", "system B")]:
    ax["likert"].bar(scale + shift, [(ratings == s).mean() for s in scale], 0.36, color=color, label=name)
ax["likert"].set(title="Likert 1-5, each answer rated separately", xlabel="rating", ylabel="share of ratings")
ax["likert"].legend()
ax["votes"].bar(["A better", "tie", "B better"], share, color=["C0", "0.75", "C1"])
ax["votes"].set(title="side by side", ylabel="share of votes")

n = np.linspace(5, 420, 200)
for name, (d, color) in designs.items():
    ax["power"].plot(n, power(n, d), color=color, lw=2, label=name)
    ax["power"].plot(PROMPTS, power(PROMPTS, d), "o", color=color)
ax["power"].axhline(0.8, color="0.6", ls="--", label="80% power")
ax["power"].axvline(PROMPTS, color="k", ls=":", lw=1, label="your number of prompts")
ax["power"].set(title="how many prompts do you need?", xlabel="prompts evaluated",
                ylabel="power (detect A > B, 5% level)", xlim=(0, 420), ylim=(0, 1.03))
ax["power"].legend(loc="lower right")

print(f"this study             Likert p = {p_likert:.4f}, side-by-side p = {p_votes:.4f}")
print(f"A win rate (no ties)   {share[0] / (share[0] + share[2]):.0%}")
if RATERS > 1:
    alpha, kappa = krippendorff_alpha(np.r_[ratings_a, ratings_b]), fleiss_kappa(votes)
    print(f"agreement              Krippendorff alpha {alpha:.2f} (Likert), Fleiss kappa {kappa:.2f} (side-by-side)")
for name, (d, _) in designs.items():
    needed = f"{np.ceil(((1.96 + 0.8416) * d.std() / d.mean()) ** 2):.0f}" if GAP > 0 else "infinitely many"
    print(f"{name:<22} power {power(PROMPTS, d):.0%}, prompts needed for 80% power: {needed}")
plt.show()
