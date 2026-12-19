"""Markov chains.

Walks at random between three weather states, compares how often each state is visited
with the stationary distribution, and shows how fast the chain forgets where it started.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CHAIN = "weather"   # weather, sticky, periodic, absorbing, uniform
START = 0           # 0 = Sunny, 1 = Cloudy, 2 = Rainy
STEPS = 1000        # length of the random walk
SEED = 1

NAMES = ["Sunny", "Cloudy", "Rainy"]
CHAINS = {          # row = state now, column = next state, every row sums to 1
    "weather": [[0.7, 0.2, 0.1], [0.3, 0.4, 0.3], [0.2, 0.4, 0.4]],
    "sticky": [[0.96, 0.03, 0.01], [0.02, 0.96, 0.02], [0.01, 0.03, 0.96]],
    "periodic": [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    "absorbing": [[0.5, 0.4, 0.1], [0.3, 0.5, 0.2], [0, 0, 1]],
    "uniform": np.full((3, 3), 1 / 3),
}


def stationary(P):
    """Solve pi P = pi together with sum(pi) = 1 (one equation too many, so least squares)."""
    A = np.vstack([P.T - np.eye(3), np.ones(3)])
    return np.linalg.lstsq(A, np.array([0, 0, 0, 1.0]), rcond=None)[0].clip(0, 1)


def walk(P, start, steps, rng):
    """The next state is drawn from the row of the current state. Nothing else is remembered."""
    states = [start]
    for _ in range(steps):
        states.append(rng.choice(3, p=P[states[-1]]))
    return np.array(states[1:])


# --- compute ------------------------------------------------------------
P = np.array(CHAINS[CHAIN], dtype=float)
pi = stationary(P)
visits = np.bincount(walk(P, START, STEPS, np.random.default_rng(SEED)), minlength=3) / STEPS

dist = [np.eye(3)[START]]          # all probability on the start state
for _ in range(30):
    dist.append(dist[-1] @ P)      # one step = one matrix multiplication
dist = np.array(dist)
distance = np.abs(dist - pi).sum(1) / 2
lambda2 = np.sort(np.abs(np.linalg.eigvals(P)))[-2]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["chain", "visits"], ["dist", "dist"], ["gap", "gap"]], figsize=(9, 9),
                             height_ratios=[1.5, 1, 0.8], layout="constrained")
colors = ["C3", "C6", "C0"]
places = np.array([[0, 0.95], [-0.95, -0.7], [0.95, -0.7]])
for i in range(3):
    for j in range(3):
        if P[i, j] < 0.005:
            continue
        a, b, width = places[i], places[j], 1 + 4 * P[i, j]   # thick arrow = likely move
        if i == j:   # loop: the chain stays where it is
            out = a / np.linalg.norm(a)
            ax["chain"].add_patch(plt.Circle(a + 0.34 * out, 0.17, fill=False, color="0.5", lw=width))
            label_at = a + 0.68 * out
        else:
            side = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a)   # two arrows, side by side
            ax["chain"].annotate("", b + 0.07 * side - 0.2 * (b - a), a + 0.07 * side + 0.2 * (b - a),
                                 arrowprops=dict(arrowstyle="-|>", color="0.5", lw=width))
            label_at = (a + b) / 2 + 0.25 * side
        ax["chain"].text(*label_at, f"{P[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax["chain"].add_patch(plt.Circle(places[i], 0.24, color=colors[i], zorder=3))
    ax["chain"].text(*places[i], NAMES[i], ha="center", va="center", color="white", weight="bold",
                     fontsize=8, zorder=4)
ax["chain"].set(title="transition probabilities", xlim=(-1.6, 1.6), ylim=(-1.4, 1.75), aspect="equal")
ax["chain"].axis("off")

ax["visits"].bar(NAMES, visits, 0.6, color=colors, label=f"share of {STEPS} steps")
ax["visits"].plot(NAMES, pi, "kD", label="stationary π")
ax["visits"].set(title="where the walker spends its time", ylim=(0, 1.35 * max(*visits, *pi)))
ax["visits"].legend(loc="upper right")

for s in range(3):
    ax["dist"].plot(dist[:, s], color=colors[s], lw=2, label=f"P({NAMES[s]})")
    ax["dist"].axhline(pi[s], color=colors[s], ls=":")
ax["dist"].set(title="probabilities after t steps (dotted: stationary π)", xlim=(0, 30), ylim=(-0.03, 1.3))
ax["dist"].legend(loc="upper right", ncols=3)
ax["gap"].semilogy(np.maximum(distance, 1e-16), color="C5", lw=2, label="distance to π")
ax["gap"].semilogy(distance[0] * np.maximum(lambda2, 1e-16) ** np.arange(31), "k--", lw=1, label="|λ₂|ᵗ")
ax["gap"].set(title="how fast the start is forgotten", xlabel="t (steps)", xlim=(0, 30),
              ylim=(max(distance.min() / 3, 1e-12), 2))
ax["gap"].legend(loc="lower left")

print("stationary π   " + " · ".join(f"{p:.3f}" for p in pi))
print("visits         " + " · ".join(f"{v:.3f}" for v in visits) + f"   after {STEPS} steps")
print(f"|λ₂|           {lambda2:.3f}")
plt.show()
