"""Trust-region policy optimization (TRPO) in a world with two rooms.

Staying in room 1 pays 1, staying in room 2 pays 2, changing rooms pays 0.
The policy has two parameters, so the return, the trust region and the paths
of three update rules can be drawn exactly.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DELTA = 0.01           # trust region size: largest average KL per update
LEARNING_RATE = 5.0    # for the ordinary gradient only
BATCH = 200            # steps of experience per update; 0 = exact expectations
START = (2.0, -2.0)    # preference for staying in room 1 and in room 2
SHOWN = 8              # update at which the trust region is drawn
UPDATES = 60
RUNS = 40
SEED = 0

GAMMA, NOISE, LIMIT = 0.9, 2.0, 9.0
FIRST_ROOM = np.array([0.8, 0.2])              # chance to begin in room 1 or 2


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def exact(theta):
    """Return per step, visits of each room and advantages A[room, (stay, leave)]."""
    stay = sigmoid(np.asarray(theta, float))
    P = np.array([[stay[0], 1 - stay[0]], [1 - stay[1], stay[1]]])
    V = np.linalg.solve(np.eye(2) - GAMMA * P, stay * [1, 2])
    visits = (1 - GAMMA) * np.linalg.solve((np.eye(2) - GAMMA * P).T, FIRST_ROOM)
    Q = np.array([[1 + GAMMA * V[0], GAMMA * V[1]], [2 + GAMMA * V[1], GAMMA * V[0]]])
    return (1 - GAMMA) * FIRST_ROOM @ V, visits, Q - V[:, None]


def collect(theta, rng):
    """A batch: the share of every (room, action) pair and its average estimated advantage."""
    stay = sigmoid(theta)
    _, visits, A = exact(theta)
    share = visits[:, None] * np.c_[stay, 1 - stay]
    if BATCH:
        counts = rng.multinomial(BATCH, share.ravel()).reshape(2, 2)
        A = A + NOISE * rng.normal(size=(2, 2)) / np.sqrt(np.maximum(counts, 1))
        share = counts / BATCH
    return share, A


def surrogate_gain(theta, new, share, A):
    """Re-weight the old data: how much better would the new policy have done?"""
    p, q = sigmoid(theta), sigmoid(new)
    ratio = np.c_[q / p, (1 - q) / (1 - p)]
    return np.sum(share * A * (ratio - 1))


def average_kl(theta, new, share):
    p, q = sigmoid(theta), sigmoid(new)
    return share.sum(1) @ (p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q)))


def natural_step(theta, share, A):
    """Gradient, and the longest step in the natural direction F⁻¹g that the KL budget allows."""
    p = sigmoid(theta)
    g = share[:, 0] * A[:, 0] * (1 - p) - share[:, 1] * A[:, 1] * p
    F = share.sum(1) * p * (1 - p) + 1e-4      # Fisher matrix: diagonal here, with a little damping
    direction = g / F
    return g, np.sqrt(2 * DELTA / (g @ direction + 1e-12)) * direction


def update(rule, theta, share, A):
    g, full = natural_step(theta, share, A)
    if rule == "ordinary gradient":
        return np.clip(theta + LEARNING_RATE * g, -LIMIT, LIMIT)
    if rule == "natural, no line search":
        return np.clip(theta + full, -LIMIT, LIMIT)
    for halvings in range(12):                 # TRPO: ask the batch before accepting
        new = np.clip(theta + 0.5**halvings * full, -LIMIT, LIMIT)
        if surrogate_gain(theta, new, share, A) > 0 and average_kl(theta, new, share) <= DELTA:
            return new
    return theta


def run(rule, rng):
    path = [np.array(START)]
    for _ in range(UPDATES):
        path.append(update(rule, path[-1], *collect(path[-1], rng)))
    return np.array(path), [exact(t)[0] for t in path]


# --- compute ------------------------------------------------------------
rules = {"ordinary gradient": "C3", "natural, no line search": "C4", "TRPO": "C0"}
runs = {rule: [run(rule, np.random.default_rng([SEED, i])) for i in range(RUNS if BATCH else 1)] for rule in rules}
best = exact((-50, 50))[0]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["plane", "plane"], ["line", "curve"]], figsize=(9, 8.5), height_ratios=[1.5, 1],
                             layout="constrained")
x, y = np.linspace(-5, 7, 90), np.linspace(-3.5, 9.3, 90)
J = np.array([[exact((a, b))[0] for a in x] for b in y])
ax["plane"].imshow(J, origin="lower", extent=(-5, 7, -3.5, 9.3), aspect="auto", vmax=2.6)
ax["plane"].contour(x, y, J, levels=[0.8, 1, 1.2, 1.4, 1.6, 1.75], colors="white", linewidths=0.8)
for (rule, color), width in zip(rules.items(), [2, 6, 2]):
    path = runs[rule][0][0][:SHOWN + 1]
    ax["plane"].plot(*path.T, "o-", color=color, lw=width, ms=width + 2, label=rule)
here = runs["TRPO"][0][0][SHOWN]
share, A = collect(here, np.random.default_rng(SEED + 1))
kl = np.array([[average_kl(here, np.array([a, b]), share) for a in x] for b in y])
ax["plane"].contour(x, y, kl, levels=[DELTA], colors="k", linewidths=2)
ax["plane"].set(title=f"return over the two parameters; outline: trust region of TRPO after {SHOWN} updates",
                xlabel="θ₁: preference for staying in room 1", ylabel="θ₂: staying in room 2",
                xlim=(-5, 7), ylim=(-3.5, 9.3))
ax["plane"].legend(loc="upper right")
ax["plane"].grid(False)

_, full = natural_step(here, share, A)
fraction = np.linspace(0, 1.6, 80)
J0, visits, A_true = exact(here)
new = [here + f * full for f in fraction]
p = sigmoid(here)
penalty = 4 * abs(A_true).max() * GAMMA / (1 - GAMMA)
bound = []
for t in new:
    q = sigmoid(t)
    true_gain = visits @ ((q - p) * (A_true[:, 0] - A_true[:, 1]))
    bound.append(J0 + true_gain - penalty * max(p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))))
true, guess = [exact(t)[0] for t in new], [J0 + surrogate_gain(here, t, share, A) for t in new]
ax["line"].plot(fraction, true, "k", label="true return")
ax["line"].plot(fraction, guess, "--", color="C1", label="surrogate from one batch")
ax["line"].plot(fraction, bound, ":", color="C2", label="guaranteed lower bound")
margin = 0.2 * np.ptp(true + guess) + 0.01
ax["line"].set(title="along TRPO's search direction", xlabel="fraction of the full step",
               ylim=(min(true + guess) - margin, max(true + guess) + margin))
ax["line"].legend()

print(f"best possible return per step: {best:.2f}")
print(f"{'update rule':<26}{'updates to 90%':>15}{f'after {UPDATES}':>12}")
for rule, color in rules.items():
    mean = np.mean([r[1] for r in runs[rule]], 0)
    reached = np.nonzero(mean > 0.9 * best)[0]
    ax["curve"].plot(mean, color=color)
    print(f"{rule:<26}{reached[0] if len(reached) else 'never':>15}{mean[-1]:>12.2f}")
ax["curve"].axhline(best, color="0.5", ls="--", lw=1)
ax["curve"].set(title=f"return, mean of {RUNS if BATCH else 1} runs", xlabel="update")
plt.show()
