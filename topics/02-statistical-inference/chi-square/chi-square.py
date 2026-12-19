"""Chi-square test: is the die fair?

Rolls a die many times, measures how far the counts are from the expected ones
with Pearson's statistic, and repeats the experiment to see how often it rejects.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

# --- knobs (same as on the page) ---------------------------------------
N = 120             # rolls per experiment
P_SIX = 1 / 6       # probability of face 6; 1/6 = fair die
EXPERIMENTS = 2000
ALPHA = 0.05
SEED = 7

FACES = 6
DF = FACES - 1      # the counts must add up to N, so only 5 of them are free


def pearson(observed):
    """Squared gaps in units of the expected count: the six terms and their sum."""
    expected = N / FACES
    terms = (observed - expected) ** 2 / expected
    return terms, terms.sum(axis=-1)


# --- compute ------------------------------------------------------------
probabilities = np.full(FACES, (1 - P_SIX) / 5)
probabilities[-1] = P_SIX
counts = np.random.default_rng(SEED).multinomial(N, probabilities, EXPERIMENTS)   # one experiment per row
terms, statistic = pearson(counts)
p_value = chi2.sf(statistic, DF)                # area of the tail beyond the statistic
critical = chi2.ppf(1 - ALPHA, DF)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
faces = np.arange(1, FACES + 1)
left.bar(faces, counts[0], 0.6, label="observed (with its term of χ²)")
for face, count, term in zip(faces, counts[0], terms[0]):
    left.annotate(f"{term:.1f}", (face, count), (0, 4), textcoords="offset points", ha="center",
                  bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
left.axhline(N / FACES, color="k", ls="--", label="expected for a fair die")
left.set(title=f"first experiment: χ² = {statistic[0]:.2f}", xlabel="face", ylabel="number of rolls",
         ylim=(0, 1.3 * max(counts[0].max(), N / FACES)))
left.legend()

end = max(25, 1.15 * statistic[0], np.quantile(statistic, 0.995))
grid = np.linspace(0.01, end, 400)
right.hist(statistic, np.linspace(0, end, 50), weights=np.full(EXPERIMENTS, 49 / (end * EXPERIMENTS)),
           color="0.8", label=f"χ² of {EXPERIMENTS} experiments")
right.plot(grid, chi2.pdf(grid, DF), "C2", lw=2.2, label=f"χ² distribution, {DF} d.f. (fair die)")
tail = grid >= statistic[0]
right.fill_between(grid[tail], chi2.pdf(grid[tail], DF), color="C7", alpha=0.4, label="p-value of the first")
right.axvline(statistic[0], color="C7", lw=2)
right.axvline(critical, color="0.4", ls="--", label=f"{ALPHA:.0%} critical value {critical:.2f}")
right.set(title="is that a lot?", xlabel="χ²", ylabel="density", xlim=(0, end))
right.legend()

print(f"first experiment   χ² = {statistic[0]:.2f}, p = {p_value[0]:.3g} -> "
      + ("reject the fair die" if p_value[0] < ALPHA else "cannot reject the fair die"))
print(f"average χ²         {statistic.mean():.2f} (degrees of freedom: {DF})")
print(f"rejection rate     {np.mean(p_value < ALPHA):.1%} of {EXPERIMENTS} experiments")
plt.show()
