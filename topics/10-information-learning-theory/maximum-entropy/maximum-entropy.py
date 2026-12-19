"""Maximum entropy principle: assume nothing you do not know.

Finds the most spread-out distribution with a given average, and checks by
random sampling that almost all sequences with that average look like it.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2, gamma, laplace, norm, uniform

# --- knobs (same as on the page) ---------------------------------------
MEAN = 4.5           # the known average roll of a die, 1.2 to 5.8
ROLLS = 100          # length of each random sequence
SEQUENCES = 3000     # number of random sequences
KNOWN = "variance"   # range, positive, variance, absolute (facts about a continuous quantity)
SEED = 5

rng = np.random.default_rng(SEED)
faces = np.arange(1, 7)


def entropy(p, axis=-1):
    return -(p * np.log2(np.maximum(p, 1e-300))).sum(axis)


def maximum_entropy(facts, averages):
    """p = exp(multipliers @ facts) / Z. Newton's method: adjust the multipliers until the averages match."""
    facts, averages = np.atleast_2d(facts), np.atleast_1d(averages)

    def solve_for(multipliers):
        e = multipliers @ facts
        weight = np.exp(e - e.max())
        return weight / weight.sum(), np.log(weight.sum()) + e.max() - multipliers @ averages

    multipliers = np.zeros(len(facts))
    p, objective = solve_for(multipliers)
    for _ in range(100):
        error = facts @ p - averages
        if abs(error).max() < 1e-10:
            break
        covariance = (facts * p) @ facts.T - np.outer(facts @ p, facts @ p)
        direction, step = np.linalg.solve(covariance, error), 1.0
        while solve_for(multipliers - step * direction)[1] > objective + 1e-12 and step > 1e-6:
            step /= 2                                       # do not overshoot: the objective must go down
        multipliers = multipliers - step * direction
        p, objective = solve_for(multipliers)
    return p, multipliers


def random_sequences(total, rolls, count, moves):
    """Uniform samples from ALL sequences with this total: raise one die by 1, lower another, repeat."""
    dice = np.full((count, rolls), total // rolls)
    dice[:, :total % rolls] += 1
    rows = np.arange(count)
    for _ in range(moves):
        i, j = rng.integers(rolls, size=(2, count))
        ok = (i != j) & (dice[rows, i] < 6) & (dice[rows, j] > 1)
        dice[rows[ok], i[ok]] += 1
        dice[rows[ok], j[ok]] -= 1
    return dice


# --- the loaded die -----------------------------------------------------
p, multiplier = maximum_entropy(faces, MEAN)
total = round(MEAN * ROLLS)
dice = random_sequences(total, ROLLS, SEQUENCES, moves=40 * ROLLS)
frequencies = (dice[:, :, None] == faces).mean(1)
best = entropy(maximum_entropy(faces, total / ROLLS)[0])
shortfall = best - entropy(frequencies)
scale = 2 * ROLLS * np.log(2)                               # 2 N ln2 (Hmax - H) follows a chi-squared law
freedom = 6 - 1 - 1                                         # faces - normalisation - one known average

# --- a continuous quantity, solved on a grid ----------------------------
CASES = {  # name: (grid, facts, averages, rivals that agree with the facts)
    "range": ((-3, 3), [], [], {"triangle": lambda x: np.maximum(0, 1 - abs(x) / 3) / 3}),
    "positive": ((0, 12), [lambda x: x], [1],
                 {"uniform": uniform(0, 2).pdf, "gamma, shape 3": gamma(3, scale=1 / 3).pdf}),
    "variance": ((-7, 7), [lambda x: x, lambda x: x**2], [0, 1],
                 {"uniform": uniform(-np.sqrt(3), 2 * np.sqrt(3)).pdf,
                  "Laplace": laplace(scale=np.sqrt(0.5)).pdf}),
    "absolute": ((-14, 14), [lambda x: x, abs], [0, 1],
                 {"uniform": uniform(-2, 4).pdf, "Gaussian": norm(scale=np.sqrt(np.pi / 2)).pdf}),
}
(low, high), facts, averages, rivals = CASES[KNOWN]
dx = (high - low) / 1401
x = low + (np.arange(1401) + 0.5) * dx
if facts:
    answer = maximum_entropy([f(x) for f in facts], averages)[0] / dx
else:
    answer = np.full_like(x, 1 / (high - low))              # nothing known but the range: uniform

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8, 9.5), layout="constrained")
top.bar(faces, p, 0.7, alpha=0.75, label="maximum entropy answer")
top.plot(faces - 0.1, frequencies[0], "C1o", label="one random sequence")
top.plot(faces + 0.1, frequencies.mean(0), "ko", label=f"average of {SEQUENCES} random sequences")
top.set(title=f"a die whose average roll is {MEAN}", xlabel="face", ylabel="probability")
top.legend()
middle.hist(shortfall, bins=50, density=True, color="C1", alpha=0.6, label=f"sequences of {ROLLS} rolls")
grid = np.linspace(0, shortfall.max(), 400)
middle.plot(grid, scale * chi2.pdf(scale * grid, freedom), "C6", lw=2,
            label=f"concentration theorem (χ², {freedom} d.f.)")
middle.set(title="how far below the maximum a random sequence falls", xlabel="entropy shortfall (bits)",
           ylabel="density", yticks=[])
middle.legend()
bottom.plot(x, answer, lw=2.5, label=f"maximum entropy, {entropy(answer) * dx:.3f} bits")
bottom.fill_between(x, answer, alpha=0.15)
for i, (name, pdf) in enumerate(rivals.items()):
    bottom.plot(x, pdf(x), color=f"C{3 + i}", label=f"{name}, {entropy(pdf(x)) * dx:.3f} bits")
bottom.set(title=f"known about a continuous quantity: {KNOWN}", xlabel="x", ylabel="density",
           xlim=(max(low, -4.5), min(high, 5)))
bottom.legend()

print("maximum entropy answer   " + " ".join(f"{v:.4f}" for v in p))
print("random sequences         " + " ".join(f"{v:.4f}" for v in frequencies.mean(0)))
print(f"multiplier               {multiplier[0]:.4f}")
print(f"each face vs one below   x {np.exp(multiplier[0]):.3f}")
print(f"entropy                  {entropy(p):.3f} bits (fair die {np.log2(6):.3f})")
print(f"average shortfall        {shortfall.mean():.4f} bits, theory {freedom / scale:.4f}")
plt.show()
