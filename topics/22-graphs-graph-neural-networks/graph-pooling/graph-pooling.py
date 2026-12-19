"""Graph pooling: how to turn a whole graph into one vector.

Builds small random graphs, squeezes each one into three numbers in six
different ways, and checks with a simple classifier which question about the
whole graph can still be answered afterwards.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ROUNDS = 0            # message-passing rounds before pooling, 0 to 5
NOISE = 0.3           # noise on the node features
KEEP = 0.3            # share of nodes kept by top-k pooling
TASK = "arrangement"  # question for the right plot: count, share, presence, arrangement
SEED = 1

TASKS = {"count": "at least 6 orange?", "share": "over 40% orange?",
         "presence": "one green node?", "arrangement": "orange on one side?"}
POOLS = ["sum", "mean", "max", "top-k", "clusters", "random clusters"]
N_TRAIN, N_TEST = 200, 400


def make_graph(task, rng):
    """Two groups joined by one bridge. Node types: 0 blue, 1 orange, 2 green."""
    n = 2 * rng.integers(5, 13)
    group = np.arange(n) % 2
    A = np.zeros((n, n))
    for i in range(n):                       # link everybody to two others of the same group
        others = np.flatnonzero((group == group[i]) & (np.arange(n) != i))
        j = rng.permutation(others)[:2]
        A[i, j] = A[j, i] = 1
    A[0, 1] = A[1, 0] = 1                    # the bridge
    label, shuffled = rng.integers(0, 2), rng.permutation(n)
    if task == "count":
        orange = shuffled[:rng.integers(6, 10) if label else rng.integers(2, 6)]
    elif task == "share":
        orange = shuffled[:round(n * (rng.uniform(0.45, 0.65) if label else rng.uniform(0.15, 0.35)))]
    elif task == "presence" or label:        # half of the nodes: anywhere, or exactly one group
        orange = shuffled[:n // 2] if task == "presence" else np.flatnonzero(group == rng.integers(0, 2))
    else:                                    # half of the nodes, spread evenly over both groups
        left, right = (shuffled[group[shuffled] == g] for g in (0, 1))
        orange = np.r_[left[:n // 4], right[:n // 2 - n // 4]]
    types = np.zeros(n, int)
    types[orange] = 1
    if task == "presence" and label:
        types[rng.integers(0, n)] = 2
    return A, types, label


def cut_in_two(A):
    """The cheapest balanced cut: sign of the second Laplacian eigenvector (Fiedler vector)."""
    return (np.linalg.eigh(np.diag(A.sum(1)) - A)[1][:, 1] > 0).astype(int)


def top_k(H, direction):
    """Keep the nodes with the best scores and multiply them by the sigmoid of their score."""
    score = H @ direction
    best = np.argsort(-score)[:max(1, round(KEEP * len(H)))]
    return (H[best] / (1 + np.exp(-score[best, None]))).mean(0)


def merge(H, cluster):
    """Average inside each cluster, then take the maximum across the clusters."""
    return np.max([H[cluster == k].mean(0) for k in (0, 1) if (cluster == k).any()], 0)


def fit_logistic(Z, y):
    """Logistic regression by Newton's method. Returns a scoring function and the training loss."""
    mean, sd = Z.mean(0), Z.std(0) + 1e-9
    def design(Z): return np.c_[(Z - mean) / sd, np.ones(len(Z))]
    D, w = design(Z), np.zeros(4)
    for _ in range(6):
        p = 1 / (1 + np.exp(-D @ w))
        w += np.linalg.solve((D.T * (p * (1 - p))) @ D + 0.5 * np.eye(4), D.T @ (y - p) - 0.5 * w)
    return (lambda Z: design(Z) @ w), np.mean(np.logaddexp(0, D @ w) - y * (D @ w))


# candidates for the score direction of top-k (a real network learns it by gradient descent)
grid = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).reshape(3, -1).T
DIRECTIONS = [d / np.linalg.norm(d) for d in grid if abs(d).sum() in (1, 3)]


def accuracies(task, rounds):
    """Test accuracy of every pooling method on one question."""
    rng = np.random.default_rng([SEED, list(TASKS).index(task)])
    nodes, y = [], []
    for _ in range(N_TRAIN + N_TEST):
        A, types, label = make_graph(task, rng)
        H = np.eye(3)[types] + rng.normal(0, NOISE, (len(A), 3))
        for _ in range(rounds):              # every node moves halfway to the average of its neighbours
            H = 0.5 * H + 0.5 * A @ H / A.sum(1, keepdims=True)
        nodes.append((H, cut_in_two(A), rng.permutation(len(A)) % 2))
        y.append(label)
    y = np.array(y)
    variants = {"sum": [lambda H, c, r: H.sum(0)], "mean": [lambda H, c, r: H.mean(0)], "max": [lambda H, c, r: H.max(0)],
                "top-k": [lambda H, c, r, d=d: top_k(H, d) for d in DIRECTIONS],
                "clusters": [lambda H, c, r: merge(H, c)], "random clusters": [lambda H, c, r: merge(H, r)]}
    result = []
    for how in POOLS:
        tried = []
        for pool in variants[how]:
            Z = np.array([pool(*g) for g in nodes])
            score, loss = fit_logistic(Z[:N_TRAIN], y[:N_TRAIN])
            tried.append((loss, np.mean((score(Z[N_TRAIN:]) > 0) == y[N_TRAIN:])))
        result.append(min(tried)[1])         # the variant with the lowest training loss
    return result


board = np.array([accuracies(task, ROUNDS) for task in TASKS])
depth = np.array([accuracies(TASK, r) for r in range(6)])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["graph", "board", "board"], ["graph2", "depth", "depth"]], figsize=(10.5, 7), layout="constrained")
rng = np.random.default_rng(SEED)
examples = {}
while len(examples) < 2:                     # one "yes" and one "no" graph
    A, types, label = make_graph(TASK, rng)
    examples[label] = A, types
for key, label in [("graph", 1), ("graph2", 0)]:
    A, types = examples[label]
    turn, far = 2.4 * (np.arange(len(A)) // 2), 0.35 + 0.42 * np.sqrt(np.arange(len(A)) // 2)
    P = np.c_[np.where(np.arange(len(A)) % 2, 2.1, -2.1) + far * np.cos(turn), far * np.sin(turn)]
    for i, j in np.argwhere(np.triu(A)):
        ax[key].plot(*P[[i, j]].T, color="0.7", lw=1, zorder=1)
    ax[key].scatter(*P.T, s=110, c=[f"C{t}" for t in types], edgecolor="white", zorder=2)
    ax[key].set(title=f"{TASKS[TASK]} {'yes' if label else 'no'}", aspect="equal")
    ax[key].axis("off")
ax["board"].imshow(board, vmin=0.4, vmax=1.15, aspect="auto")
for (r, c), v in np.ndenumerate(board):
    ax["board"].text(c, r, f"{v:.0%}", ha="center", va="center", color="white" if v > 0.85 else "k",
                     weight="bold" if v > board[r].max() - 0.015 else "normal")
ax["board"].set_xticks(range(6), [p.replace(" ", "\n") for p in POOLS])
ax["board"].set_yticks(range(4), TASKS.values())
ax["board"].set_title(f"test accuracy with {ROUNDS} rounds of message passing (50% = guessing)")
ax["board"].grid(False)
for i, how in enumerate(POOLS):
    ax["depth"].plot(depth[:, i], "o-", color=f"C{[0, 2, 1, 3, 6, 4][i]}", label=how)
ax["depth"].set(title=f'"{TASKS[TASK]}" after more message passing', xlabel="rounds before pooling",
                ylabel="test accuracy", ylim=(0.4, 1.03))
ax["depth"].legend(ncols=3, loc="lower right")

print(f"{'question':<22}" + "".join(f"{p:>17}" for p in POOLS))
for name, row in zip(TASKS.values(), board):
    print(f"{name:<22}" + "".join(f"{v:>17.1%}" for v in row))
print(f"\n{TASKS[TASK]} with the maximum, after 0 to 5 rounds: " + ", ".join(f"{v:.0%}" for v in depth[:, 2]))
plt.show()
