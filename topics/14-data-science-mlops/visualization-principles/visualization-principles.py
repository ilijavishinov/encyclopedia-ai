"""Visualization principles: the same five numbers in five codes, and what readers make of them.

Draws one small dataset as positions, lengths, angles, areas and shades, simulates readers who judge
"B is how many % of A?", and shows how much a cut axis exaggerates a change.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

# --- knobs (same as on the page) ---------------------------------------
VALUES = [88, 36, 60, 45, 72]   # five numbers between 10 and 100
A = 0                           # position of the larger mark in the comparison, 0 to 4
B = 2                           # position of the smaller one
AXIS_START = 80                 # bottom right plot: where the axis of the second pair of bars starts, 0 to 95
GROWTH = 8                      # true growth in %, 1 to 40
READERS = 4000
SEED = 5

# exponent of Stevens' law and random reading error in percentage points.
# Toy values, chosen to follow the published ranking (position best, shade worst).
CODES = {"position": (1.0, 3.0), "length": (1.0, 5.5), "angle": (1.0, 7.0), "area": (0.87, 8.0), "shade": (0.7, 12.0)}


def judge(true_percent, exponent, spread, rng):
    """What a reader says: the true ratio bent by the power law, plus noise."""
    seen = 100 * (true_percent / 100)**exponent
    return np.clip(seen + rng.normal(0, spread, np.shape(true_percent)), 1, 100)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
questions = rng.uniform(10, 93, READERS)
errors = {name: abs(judge(questions, a, sd, rng) - questions) for name, (a, sd) in CODES.items()}
log_scores = {name: np.log2(e + 1 / 8).mean() for name, e in errors.items()}
first, second = 100, 100 + GROWTH
lie_factor = first / (first - AXIS_START)

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(11, 6), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.35])
axes = top.subplots(1, 5)
x, v = np.arange(5), np.array(VALUES, float)
strong = [1.0 if i in (A, B) else 0.35 for i in x]
starts = rng.uniform(0, 108 - v)

for i in x:
    axes[0].plot(i, v[i], "o", color="C0", ms=8, alpha=strong[i])
    axes[1].bar(i, v[i], 0.5, bottom=starts[i], color="C0", alpha=strong[i])
    axes[3].add_patch(Circle((i, 0), 0.5 * np.sqrt(v[i] / 100), color="C0", alpha=strong[i], lw=0))
    axes[4].imshow([[v[i]]], vmin=0, vmax=100, extent=(i - 0.4, i + 0.4, -1, 1), aspect="auto")
wedges, _ = axes[2].pie(v, startangle=90, counterclock=False, colors=["C0"] * 5, wedgeprops=dict(ec="w"),
                        labels=["A" if i == A else "B" if i == B else "" for i in x])
for wedge, alpha in zip(wedges, strong):
    wedge.set_alpha(alpha)
axes[0].set(ylim=(0, 108), xlim=(-0.6, 4.6))
axes[1].set(ylim=(0, 108), xlim=(-0.6, 4.6))
axes[3].set(xlim=(-0.6, 4.6), ylim=(-2, 2), aspect="equal")
axes[4].set(xlim=(-0.6, 4.6), ylim=(-1.6, 1.6))
for ax, name in zip(axes, CODES):
    ax.set_title(name)
    if name != "angle":
        ax.set_yticks([])
        ax.set_xticks([A, B], ["A", "B"])
        ax.grid(False)
        ax.spines[:].set_visible(False)

left, middle, right = bottom.subplots(1, 3, width_ratios=[1.6, 1, 1])
left.boxplot(list(errors.values()), whis=(10, 90), showfliers=False, medianprops=dict(color="C1"), tick_labels=list(errors))
left.plot(range(1, 6), [e.mean() for e in errors.values()], "D", color="C0", label="average error")
left.set(title="how far off are simulated readers?", ylabel="percentage points", ylim=(0, None))
left.legend(loc="upper left")
for ax, start in [(middle, 0), (right, AXIS_START)]:
    ax.bar(["last year", "this year"], [first, second], color=["C0", "C1"])
    ax.set(title=f"axis from {start}", ylim=(start, start + 1.1 * (second - start)))

print(f"B is {v[B] / v[A]:.0%} of A\n")
print(f"{'code':<10}{'average error':>14}{'log2 score':>12}")
for name, e in errors.items():
    print(f"{name:<10}{e.mean():>14.1f}{log_scores[name]:>12.2f}")
print(f"\ntrue growth {GROWTH}%, growth you see {GROWTH * lie_factor:.0f}%, lie factor {lie_factor:.2f}")
plt.show()
