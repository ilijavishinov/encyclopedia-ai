"""Neural algorithmic reasoning: teach a graph network one step of an algorithm.

Three tiny graph networks learn one round of Bellman-Ford (or of averaging) from
graphs with 8 nodes. They differ only in how they combine messages. Then they are
run on graphs up to eight times larger.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TASK = "shortest paths"   # shortest paths (Bellman-Ford), averaging
TEST_NODES = 16           # size of the graph in the left plot
SCALE = 1.0               # multiply all numbers in the test graphs, 0.5 to 5
STEPS = 2000
SEED = 1
HIDDEN, TRAIN_NODES = 8, 8


def make_graph(n, rng, scale=1.0):
    """Connected random graph, about 3.5 links per node. Returns a matrix of link lengths (inf: no link)."""
    W = np.full((n, n), np.inf)
    order = rng.permutation(n)
    missing = round(1.75 * n)
    pairs = [(order[i], order[rng.integers(max(0, i - 4), i)]) for i in range(1, n)]
    while missing > 0:
        i, j = pairs.pop(0) if pairs else rng.integers(0, n, 2)
        if i != j and np.isinf(W[i, j]):
            W[i, j] = W[j, i] = scale * rng.uniform(0.1, 1)
            missing -= 1
    np.fill_diagonal(W, 0)
    return W


def exact_round(W, d):
    if TASK == "averaging":                              # mean over a node and its neighbours
        near = np.isfinite(W)
        return near @ d / near.sum(1)
    return (d[:, None] + W).min(0)                       # Bellman-Ford


def run_exactly(W, start, scale=1.0):
    """All intermediate states of the real algorithm."""
    d = np.full(len(W), 0.0 if TASK == "averaging" else np.inf)
    d[start] = scale if TASK == "averaging" else 0
    states = [d]
    for _ in range(6 if TASK == "averaging" else len(W)):
        new = exact_round(W, states[-1])
        if np.array_equal(new, states[-1]):
            break
        states.append(new)
    return states


class LearnedRound:
    """new value = g(combine over neighbours of f(value of the neighbour, link length))"""

    def __init__(self, combine, rng):
        self.combine, self.t = combine, 0
        self.w = [np.r_[rng.normal(0, np.sqrt(2 / (a + b)), (a, b)), np.full((1, b), 0.02)]
                  for a, b in [(2, HIDDEN), (HIDDEN, HIDDEN), (HIDDEN, 1)]]
        self.m, self.s = [0 * w for w in self.w], [0 * w for w in self.w]

    def forward(self, W, d):
        """Only nodes that already have a value send messages. Returns NaN for nodes that hear nothing."""
        sender, node = np.nonzero(np.isfinite(W) & np.isfinite(d)[:, None])
        one = np.ones((len(sender), 1))
        x = np.c_[d[sender], W[sender, node], one]
        h = np.c_[np.maximum(x @ self.w[0], 0), one]
        message = h @ self.w[1]
        heard = np.bincount(node, minlength=len(d))
        if self.combine == "max":
            total = np.full((len(d), HIDDEN), -np.inf)
            np.maximum.at(total, node, message)
            share = message == total[node]               # only the largest message gets a gradient
        else:
            total = np.zeros((len(d), HIDDEN))
            np.add.at(total, node, message)
            share = np.ones_like(message)
            if self.combine == "mean":
                total /= np.maximum(heard, 1)[:, None]
                share /= heard[node][:, None]
        total[heard == 0] = 0
        out = np.c_[total, np.ones(len(d))] @ self.w[2]
        return np.where(heard > 0, out[:, 0], np.nan), (x, h, share, node, total)

    def learn(self, W, d, target):
        out, (x, h, share, node, total) = self.forward(W, d)
        error = np.nan_to_num(out - target)[:, None] * 2 / np.isfinite(out).sum()
        g2 = np.c_[total, np.ones(len(d))].T @ error
        back = (error @ self.w[2][:-1].T)[node] * share
        g1 = h.T @ back
        g0 = x.T @ ((back @ self.w[1][:-1].T) * (h[:, :-1] > 0))
        self.t += 1
        rate = 0.006 * (1 - 0.95 * self.t / STEPS)
        for w, g, m, s in zip(self.w, (g0, g1, g2), self.m, self.s):     # Adam
            m += 0.1 * (g - m)
            s += 0.001 * (g**2 - s)
            w -= rate * m / (1 - 0.9**self.t) / (np.sqrt(s / (1 - 0.999**self.t)) + 1e-8)

    def run(self, W, d, rounds):
        for _ in range(rounds):
            d = self.forward(W, d)[0]
            d = np.where(np.isnan(d), np.inf, d)
        return d


# --- train: one round of the network should equal one round of the algorithm -----
rng = np.random.default_rng(SEED)
networks = {c: LearnedRound(c, np.random.default_rng(SEED)) for c in ("max", "mean", "sum")}
for _ in range(STEPS):
    n = 6 * TRAIN_NODES                                   # six small graphs side by side in one matrix
    W, before, after = np.full((n, n), np.inf), np.empty(n), np.empty(n)
    for k in range(0, n, TRAIN_NODES):
        part = slice(k, k + TRAIN_NODES)
        W[part, part] = make_graph(TRAIN_NODES, rng)
        states = run_exactly(W[part, part], rng.integers(TRAIN_NODES))
        t = rng.integers(len(states))
        before[part], after[part] = states[t], states[min(t + 1, len(states) - 1)]
    for network in networks.values():
        network.learn(W, before, np.where(np.isfinite(after), after, 0))

# --- test on larger graphs ----------------------------------------------
sizes = [8, 16, 32, 64]
error = {c: np.zeros((len(sizes), 10)) for c in networks}
for r, n in enumerate(sizes):
    for k in range(10):
        W = make_graph(n, rng, SCALE)
        states = run_exactly(W, 0, SCALE)
        for c, network in networks.items():
            guess = network.run(W, states[0], len(states) - 1)
            error[c][r, k] = abs(guess - states[-1]).mean() / abs(states[-1]).mean()

# --- draw ---------------------------------------------------------------
COLORS = {"max": "C0", "mean": "C2", "sum": "C1"}
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.6), layout="constrained")
W = make_graph(TEST_NODES, rng, SCALE)
states = run_exactly(W, 0, SCALE)
for c, network in networks.items():
    left.scatter(states[-1], network.run(W, states[0], len(states) - 1), s=28, color=COLORS[c],
                 label=f"combine by {c}")
    right.plot(sizes, error[c].mean(1), "o-", color=COLORS[c], label=f"combine by {c}")
edge = states[-1].max() * 1.08
left.plot([0, edge], [0, edge], "k--", lw=1, label="perfect")
left.set(title=f"one test graph, {TEST_NODES} nodes", xlabel=f"true result ({TASK})", ylabel="learned",
         ylim=(-0.1 * edge, 2 * edge))
left.legend()
right.axvline(TRAIN_NODES, color="k", ls=":", label="size used for training")
right.set(title="average error", xlabel="nodes in the test graph", ylabel="relative error",
          xscale="log", yscale="log",
          xticks=sizes, xticklabels=sizes)
right.minorticks_off()
right.legend()

print(f"task: {TASK}, trained on {TRAIN_NODES} nodes, numbers in the test x {SCALE:g}\n")
print(f"{'relative error':<16}" + "".join(f"{n:>6} nodes" for n in sizes))
for c in networks:
    print(f"{'combine by ' + c:<16}" + "".join(f"{e:>12.1%}" for e in error[c].mean(1)))
plt.show()
