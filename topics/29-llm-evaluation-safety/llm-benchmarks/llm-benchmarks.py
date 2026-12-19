"""LLM benchmarks: floors, ceilings and saturation.

Computes the expected score of four toy benchmarks as a model's capability grows,
and where each of them can still tell two similar models apart.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CAPABILITY = 1.0     # capability theta of the model you measure (toy units, -3 to 7)
GAP = 0.3            # capability difference the benchmark should detect
WRONG_KEYS = 0.0     # share of items with a wrong answer key
CONTAMINATION = 0.0  # share of test items seen in training

BENCHMARKS = {       # name: (guessing rate, mean difficulty, sd of difficulty, items, colour)
    "MMLU-like quiz": (0.25, -0.6, 1.3, 14000, "C0"),
    "GPQA-like expert quiz": (0.25, 1.8, 0.9, 198, "C1"),
    "SWE-bench-like tasks": (0.0, 1.4, 1.4, 500, "C2"),
    "HLE-like frontier exam": (0.03, 4.0, 1.0, 2500, "C6"),
}
SLOPE = 1.5          # how sharply one item separates weaker from stronger models


def share_solved(theta, mean, sd):
    """Average of sigmoid(SLOPE * (theta - b)) over item difficulties b ~ N(mean, sd^2)."""
    z = np.linspace(-4, 4, 41)
    weight = np.exp(-z**2 / 2)
    p = 1 / (1 + np.exp(-SLOPE * (np.asarray(theta)[..., None] - mean - sd * z)))
    return p @ weight / weight.sum()


def expected_score(theta, name, leaked=None):
    """Leaked items are always right; the rest need a correct key and skill or a lucky guess."""
    guess, mean, sd, *_ = BENCHMARKS[name]
    leaked = CONTAMINATION if leaked is None else leaked
    return leaked + (1 - leaked) * (1 - WRONG_KEYS) * (guess + (1 - guess) * share_solved(theta, mean, sd))


def separation(theta, name):
    """Expected score gap between theta and theta + GAP in units of its standard error."""
    s1, s2 = expected_score(theta, name), expected_score(theta + GAP, name)
    variance = (s1 * (1 - s1) + s2 * (1 - s2)) / BENCHMARKS[name][3]
    return (s2 - s1) / np.sqrt(np.maximum(variance, 1e-12 / BENCHMARKS[name][3]))


def status(theta, name):
    if separation(theta, name) >= 2:
        return "separates"
    solved = share_solved(theta, *BENCHMARKS[name][1:3])
    return "at the floor" if solved < 0.12 else "saturated" if solved > 0.88 else "too few items"


# --- draw ---------------------------------------------------------------
theta = np.linspace(-3, 7, 201)
fig, (top, ax) = plt.subplots(2, 1, figsize=(8.5, 8), height_ratios=[1.5, 1], sharex=True,
                              layout="constrained")
for name, (guess, _, _, items, color) in BENCHMARKS.items():
    score, z = expected_score(theta, name), separation(theta, name)
    top.plot(theta, score, color=color, lw=1.2, alpha=0.7)
    top.plot(theta, np.where(z >= 2, score, np.nan), color=color, lw=4)       # the useful stretch
    top.plot([], [], color=color, label=f"{name} ({items:,} items)")
    top.plot(CAPABILITY, expected_score(CAPABILITY, name), "o", color=color, mec="white")
    if CONTAMINATION > 0:
        top.plot(theta, expected_score(theta, name, leaked=0), color=color, lw=1.2, ls="--")
    ax.plot(theta, z, color=color)
top.plot([], [], color="0.4", lw=4, label=f"thick: separates models {GAP:g} apart (z ≥ 2)")
if CONTAMINATION > 0:
    top.plot([], [], color="0.4", ls="--", label="without contamination")
top.axhline(0.25, color="0.5", ls=":", lw=1)
top.annotate("chance, 4 options", (-2.9, 0.25), xytext=(0, -11), textcoords="offset points",
             fontsize=8.5, color="0.4")
if WRONG_KEYS > 0:
    top.axhspan(1 - WRONG_KEYS, 1.03, color="C7", alpha=0.15, label="unreachable: wrong keys")
top.set(title="expected score", ylabel="score", ylim=(0, 1.03), xlim=(-3, 7))
top.legend(loc="center left", bbox_to_anchor=(1, 0.5))
ax.axhspan(0, 2, color="C7", alpha=0.08)
ax.axhline(2, color="0.5", ls="--", lw=1.2)
ax.set(title=f"can it tell θ from θ + {GAP:g}?", xlabel="model capability θ (toy units)",
       ylabel="separation z", ylim=(0, 10))
for a in (top, ax):
    a.axvline(CAPABILITY, color="k", ls=":", lw=1)

print(f"capability θ = {CAPABILITY:g}, gap to detect {GAP:g}")
for name, (*_, items, _) in BENCHMARKS.items():
    score, z = expected_score(CAPABILITY, name), separation(theta, name)
    error = 1.96 * np.sqrt(score * (1 - score) / items)
    useful = theta[z >= 2]
    window = f"θ = {useful[0]:.1f} to {useful[-1]:.1f}" if len(useful) else f"nowhere (best z {z.max():.1f})"
    print(f"{name:<23}{score:6.1%} ±{100 * error:.1f}  z = {separation(CAPABILITY, name):4.1f}  "
          f"{status(CAPABILITY, name):<14} useful: {window}")
plt.show()
