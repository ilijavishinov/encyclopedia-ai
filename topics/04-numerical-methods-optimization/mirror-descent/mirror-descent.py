"""Mirror descent & natural gradient.

Runs projected, entropic mirror, plain-logit and natural gradient descent on the
probability simplex, then compares Hedge with Euclidean steps for many experts.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
OBJECTIVE = "cross-entropy"  # cross-entropy, linear, squared distance
STEP = 0.2                   # step size η, 0.01 .. 3
START = (0.15, 0.2, 0.65)    # starting probabilities
STEPS = 150
ROUNDS, RUNS = 500, 5        # online-learning experiment
SEED = 100                   # only used by the online-learning experiment

# the distribution q to reach; for "linear": the cost of each option
TARGET = np.array({"cross-entropy": [0.8, 0.15, 0.05], "linear": [0.6, 0.2, 0.5],
                   "squared distance": [0.5, 0.3, 0.2]}[OBJECTIVE])
TINY = 1e-300


def f(p):
    """Objective; p has its three probabilities on the last axis."""
    if OBJECTIVE == "cross-entropy":
        return -np.log(np.maximum(p, TINY)) @ TARGET
    return p @ TARGET if OBJECTIVE == "linear" else np.sum((p - TARGET)**2, axis=-1)


def gradient(p):
    if OBJECTIVE == "cross-entropy":
        return -TARGET / np.maximum(p, TINY)
    return TARGET if OBJECTIVE == "linear" else 2 * (p - TARGET)


f_star = TARGET.min() if OBJECTIVE == "linear" else f(TARGET)


def project(u):
    """Closest point of the simplex: subtract one threshold from all entries, cut at 0."""
    top = np.sort(u)[::-1]
    thresholds = (np.cumsum(top) - 1) / np.arange(1, len(u) + 1)
    p = np.maximum(u - thresholds[np.flatnonzero(top > thresholds)[-1:]].sum(), 0)
    if abs(p.sum() - 1) > 1e-9:                 # huge steps lose the threshold to round-off: use the corner
        p = np.eye(len(u))[np.argmax(u)]
    return p


def softmax(theta):
    e = np.exp(theta - theta.max())
    return e / e.sum()


# --- one step of each method; the state is p for the first two, the logits θ = log p for the others ---
def projected_step(p):
    return project(p - STEP * gradient(p))


def mirror_step(p):
    g = gradient(p)
    w = p * np.exp(-STEP * (g - g.min()))       # multiplicative; subtracting the minimum avoids overflow
    with np.errstate(invalid="ignore"):         # with a very large step all of w can underflow to 0: NaN
        return w / w.sum()


def logit_step(theta, natural=False):
    p = softmax(theta)
    fisher = np.diag(p) - np.outer(p, p)        # also the Jacobian dp/dθ
    direction = fisher @ gradient(p)            # chain rule: gradient with respect to θ
    if natural:                                 # F is singular along (1,1,1): adding 1/3 gives the pseudo-inverse
        direction = np.linalg.solve(fisher + 1 / 3 + 1e-12 * np.eye(3), direction)
    return theta - STEP * direction


def run(step, logits=False):
    state = np.log(START) if logits else np.array(START)
    states = [state]
    for _ in range(STEPS):
        states.append(step(states[-1]))
    return np.array([softmax(s) for s in states]) if logits else np.array(states)


def regret(experts):
    """Hedge (entropic) and projected gradient on random 0/1 losses; expert 0 is the good one."""
    eta_hedge, eta_euclid = np.sqrt(8 * np.log(experts) / ROUNDS), np.sqrt(2 / (experts * ROUNDS))
    total = np.zeros(2)
    for r in range(RUNS):
        rng = np.random.default_rng(SEED + 7 * r + experts)
        losses = (rng.random((ROUNDS, experts)) < np.r_[0.35, np.full(experts - 1, 0.5)]).astype(float)
        hedge = euclid = np.full(experts, 1 / experts)
        for c in losses:
            total += hedge @ c, euclid @ c
            hedge = hedge * np.exp(-eta_hedge * c)
            hedge /= hedge.sum()
            euclid = project(euclid - eta_euclid * c)
        total -= losses.sum(0).min()            # compare with the best expert in hindsight
    return total / RUNS


# --- compute ------------------------------------------------------------
paths = {"natural gradient on logits": (run(lambda s: logit_step(s, natural=True), logits=True), "C2"),
         "projected gradient (Euclidean)": (run(projected_step), "C3"),
         "plain gradient on softmax logits": (run(logit_step, logits=True), "C7"),
         "mirror descent (entropy)": (run(mirror_step), "C0")}
experts = 2 ** np.arange(1, 10)
hedge, euclid = np.array([regret(d) for d in experts]).T

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["simplex", "loss"], ["simplex", "regret"]], figsize=(11, 5.6),
                             width_ratios=[1.2, 1], layout="constrained")
to_xy = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])      # corners of the triangle
gx, gy = np.meshgrid(np.linspace(0, 1, 300), np.linspace(0, np.sqrt(3) / 2, 260))
p3 = gy / (np.sqrt(3) / 2)
bary = np.stack([1 - gx - 0.5 * p3, gx - 0.5 * p3, p3], -1)    # probabilities at every pixel
scale = {"cross-entropy": 2, "linear": 0.4, "squared distance": 0.8}[OBJECTIVE]    # only for the colours
height = np.sqrt(np.maximum(f(np.maximum(bary, 1e-9)) - f_star, 0) / scale)
height[bary.min(-1) < 0] = np.nan
ax["simplex"].imshow(height, origin="lower", extent=[0, 1, 0, to_xy[2, 1]], vmin=0, vmax=1.2)
ax["simplex"].plot(*to_xy[[0, 1, 2, 0]].T, color="0.5")
for name, (p, color) in paths.items():
    wide = dict(lw=7, alpha=0.4) if "natural" in name else dict(lw=2)
    ax["simplex"].plot(*(p @ to_xy).T, color=color, **wide)
    ax["simplex"].plot(*(p[-1] @ to_xy), "o", color=color, ms=6, clip_on=False)
    gap = np.log10(np.clip(np.nan_to_num(f(p) - f_star, nan=10), 1e-12, 10))
    ax["loss"].plot(gap, color=color, label=name, **wide)
ax["simplex"].plot(*(np.array(START) @ to_xy), "ko", mfc="none", ms=9, label="start")
if OBJECTIVE != "linear":
    ax["simplex"].plot(*(TARGET @ to_xy), "kx", ms=9, mew=2, label="minimum q")
for i, (ha, shift) in enumerate([("left", -16), ("right", -16), ("center", 6)]):
    ax["simplex"].annotate(f"p{'₁₂₃'[i]} = 1", to_xy[i], (0, shift), textcoords="offset points", ha=ha)
ax["simplex"].axis("off")
ax["simplex"].set_title(f"{OBJECTIVE}, η = {STEP:g} (pale = low f)", pad=20)
ax["simplex"].legend(loc="upper left")
ax["loss"].set(title="convergence", xlabel="iteration", ylabel="log₁₀ (f − f*)", ylim=(-12.4, 1.2))
ax["loss"].legend(loc="center right", frameon=True)
ax["regret"].semilogx(experts, euclid, "o-", color="C3", ms=4, base=2, label="projected online gradient")
ax["regret"].semilogx(experts, hedge, "o-", color="C0", ms=4, base=2, label="Hedge = entropic mirror descent")
ax["regret"].set(title=f"regret after {ROUNDS} rounds", xlabel="number of experts", ylim=(0, None))
ax["regret"].legend(loc="upper left")

print("steps until f − f* < 1e-6:")
for name, (p, _) in paths.items():
    below = np.flatnonzero(f(p) - f_star < 1e-6)
    print(f"  {name:<34}{below[0] if len(below) else f'not within {STEPS}'}")
mirror, natural = paths["mirror descent (entropy)"][0], paths["natural gradient on logits"][0]
print(f"largest mirror − natural gap        {abs(mirror - natural).max():.1e}")
print(f"regret with {experts[0]} experts               projected {euclid[0]:.1f}, Hedge {hedge[0]:.1f}")
print(f"regret with {experts[-1]} experts             projected {euclid[-1]:.1f}, Hedge {hedge[-1]:.1f}")
plt.show()
