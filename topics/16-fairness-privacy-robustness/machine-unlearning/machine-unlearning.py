"""Machine unlearning: making a model forget.

Twelve people ask to be forgotten. Compares doing nothing, retraining, shards (SISA), one Newton step and
gradient ascent: how close does each come to a model that never saw them, and how much work does it take?
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FORGET = "group"         # "group": 12 people who share one spot, "random": 12 random people, or a list like [3]
SHARDS = 5               # number of separate models in SISA
ASCENT_STEPS = 20        # steps uphill on the loss of the forget set
PENALTY = 0.1            # L2 penalty: smaller = the model bends more for single people
SEED = 1
N, GROUP, STEP_SIZE = 240, 12, 0.01

rng = np.random.default_rng(SEED)


def people(n):
    """Rows (a, b); class 1 lies below a wavy border, with a small gap around it."""
    P = rng.uniform([-1.5, -1], [1.5, 1], (4 * n, 2))
    border = 0.45 * np.sin(2.2 * P[:, 0]) + 0.1
    keep = abs(P[:, 1] - border) > 0.1
    return P[keep][:n], (P[:, 1] < border)[keep][:n].astype(float)


def features(P):
    """A constant and 63 bell-shaped bumps on a grid."""
    centers = np.stack(np.meshgrid(np.linspace(-1.6, 1.6, 9), np.linspace(-1.1, 1.1, 7)), -1).reshape(-1, 2)
    d2 = ((P[:, None, :] - centers)**2).sum(-1)
    return np.c_[np.ones(len(P)), 2 * np.exp(-d2 / (2 * 0.34**2))]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def newton_step(w, rows, penalty):
    """One step towards the best weights for these rows."""
    p = sigmoid(Z[rows] @ w)
    gradient = Z[rows].T @ (p - y[rows]) + penalty * w
    hessian = (Z[rows].T * (p * (1 - p))) @ Z[rows] + penalty * np.eye(len(w))
    return w - np.linalg.solve(hessian, gradient)


def fit(rows, penalty=PENALTY):
    """Logistic regression. Returns the weights and how many rows were read."""
    w = np.zeros(Z.shape[1])
    for step in range(1, 26):
        new = newton_step(w, rows, penalty)
        change, w = abs(new - w).max(), new
        if change < 1e-5:
            break
    return w, step * len(rows)


def belief(models, Q):
    """Average probability of class 1 over the models (one model, or all shards)."""
    return np.mean([sigmoid(Q @ w) for w in models], axis=0)


# --- data: 12 people of class 1 sit in the middle of class 0 ----------------
P, y = people(N - GROUP)
P = np.vstack([rng.normal([-0.75, 0.5], 0.11, (GROUP, 2)), P])
y = np.r_[np.ones(GROUP), y]
Z = features(P)
P_test, y_test = people(4000)
Z_test = features(P_test)
g1, g2 = np.meshgrid(np.linspace(-1.5, 1.5, 100), np.linspace(-1, 1, 70))
Z_map = features(np.c_[g1.ravel(), g2.ravel()])

if FORGET == "group":
    gone = np.arange(GROUP)
elif FORGET == "random":
    gone = rng.choice(N, 12, replace=False)
else:
    gone = np.array(FORGET)
rest = np.setdiff1d(np.arange(N), gone)

# --- forget ---------------------------------------------------------------
full, _ = fit(np.arange(N))
gold, work_gold = fit(rest)                                       # the model that never saw them

newton = newton_step(full, rest, PENALTY)

ascent_path = [full]
for _ in range(60):
    w = ascent_path[-1]
    ascent_path.append(w + STEP_SIZE * Z[gone].T @ (sigmoid(Z[gone] @ w) - y[gone]))

shard = rng.permutation(N) % SHARDS
shards_before, shards_after, reads, reads_all = [], [], 0, 0
for s in range(SHARDS):
    before, r_before = fit(np.flatnonzero(shard == s), PENALTY / SHARDS)
    touched = np.any(shard[gone] == s)
    after, r_after = fit(rest[shard[rest] == s], PENALTY / SHARDS) if touched else (before, 0)
    shards_before.append(before)
    shards_after.append(after)
    reads += r_after
    reads_all += r_after if touched else r_before

# name: (models, gold standard, share of the work of a full retraining, colour)
methods = {
    "do nothing": ([full], [gold], 0.001, "C1"),
    "retrain": ([gold], [gold], 1.0, "C5"),
    f"{SHARDS} shards": (shards_after, shards_after, max(reads / reads_all, 0.001), "C2"),
    "Newton step": ([newton], [gold], len(rest) / work_gold, "C6"),
    f"{ASCENT_STEPS} ascent steps": ([ascent_path[ASCENT_STEPS]], [gold],
                                     ASCENT_STEPS * len(gone) / work_gold, "C3"),
}


def distance(models, reference):
    return abs(belief(models, Z_map) - belief(reference, Z_map)).mean()


def own_label(models):
    """How much the model believes in the true labels of the forgotten people."""
    p = belief(models, Z[gone])
    return np.where(y[gone] == 1, p, 1 - p)


# --- draw ---------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.8), layout="constrained")
for ax, (name, (models, reference, _, _)) in zip(axes.ravel(), methods.items()):
    z = belief(models, Z_map).reshape(g1.shape)
    ax.contourf(g1, g2, z > 0.5, levels=[-0.5, 0.5, 1.5], colors=["C0", "C1"], alpha=0.2)
    ax.contour(g1, g2, z, levels=[0.5], colors="k", linewidths=2)
    ax.contour(g1, g2, belief(reference, Z_map).reshape(g1.shape), levels=[0.5], colors="C5", linestyles="--")
    ax.scatter(*P[rest].T, s=5, c=np.where(y[rest] == 1, "C1", "C0"))
    ax.scatter(*P[gone].T, s=26, marker="x", c=np.where(y[gone] == 1, "C1", "C0"))
    ax.set(title=f"{name}: distance {distance(models, reference):.3f}", xticks=[], yticks=[])
ax = axes[1, 2]
steps = np.arange(1, 61)
ax.plot(steps * len(gone) / work_gold, [distance([w], [gold]) for w in ascent_path[1:]], color="C3")
for name, (models, reference, work, color) in methods.items():
    ax.plot(work, distance(models, reference), "o", color=color, ms=8, label=name)
ax.set(title="closeness against work", xscale="log", xlabel="work compared with retraining",
       ylabel="distance to never seen")
ax.legend(fontsize=7)

print(f"{'':<18}{'belief in their labels':>24}{'distance':>10}{'work':>8}{'test acc.':>11}")
for name, (models, reference, work, _) in methods.items():
    accuracy = np.mean((belief(models, Z_test) > 0.5) == y_test)
    print(f"{name:<18}{own_label(models).mean():>24.0%}{distance(models, reference):>10.4f}"
          f"{0 if work <= 0.001 else work:>8.1%}{accuracy:>11.1%}")
accuracy = np.mean((belief(shards_before, Z_test) > 0.5) == y_test)
print(f"never seen: belief {own_label([gold]).mean():.0%}")
print(f"{SHARDS} shards before forgetting: test accuracy {accuracy:.1%}")
print(f"best ascent: distance {min(distance([w], [gold]) for w in ascent_path):.4f} after "
      f"{np.argmin([distance([w], [gold]) for w in ascent_path])} steps")
plt.show()
