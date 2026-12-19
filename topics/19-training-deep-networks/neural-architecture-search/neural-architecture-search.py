"""Neural architecture search on a tiny search space.

Trains all 125 architectures of a three-slot search space three times: once as the
score a search sees, twice to measure the real quality. Then compares random search,
regularized evolution and successive halving by looking results up in that table.
"""
from itertools import product

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BUDGET = 10          # budget at which results are printed, in full trainings (5 to 40)
FIRST_LOOK = 0       # successive halving: first decision after 0: 15 epochs, 1: 30, 2: 60
SEARCHES = 150       # simulated searches per strategy
SEED = 3

OPERATIONS = [("skip", 0), ("ReLU", 4), ("ReLU", 10), ("tanh", 4), ("tanh", 10)]
LABELS = ["skip", "ReLU 4", "ReLU 10", "tanh 4", "tanh 10"]
LOOKS = [15, 30, 60, 120]                     # epochs at which the accuracy is measured
MAX_BUDGET, POPULATION, TOURNAMENT, BRACKET = 40, 8, 3, 16
rng = np.random.default_rng(SEED)


def spirals(n):
    """Two interleaved spirals with a little noise."""
    label, t = np.arange(n) % 2, rng.random(n)
    radius, angle = 0.12 + 0.83 * t, 8 * t + np.pi * label
    return np.c_[radius * np.cos(angle), radius * np.sin(angle)] + rng.normal(0, 0.03, (n, 2)), label[:, None]


def train(layers):
    """Full-batch Adam on the cross-entropy. Returns the validation accuracy at the four looks."""
    sizes = [2] + [width for _, width in layers] + [1]
    relu = [kind == "ReLU" for kind, _ in layers]
    W = [rng.normal(0, np.sqrt((2 if i < len(relu) and relu[i] else 1) / a), (a, b))
         for i, (a, b) in enumerate(zip(sizes, sizes[1:]))]
    b = [rng.normal(0, 0.5, n) for n in sizes[1:-1]] + [np.zeros(1)]
    params = W + b
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]

    def forward(x):
        outputs = [x]
        for i, (Wi, bi) in enumerate(zip(W, b)):
            z = outputs[-1] @ Wi + bi
            outputs.append(z if i == len(relu) else np.maximum(z, 0) if relu[i] else np.tanh(z))
        return outputs

    accuracy = []
    for epoch in range(1, LOOKS[-1] + 1):
        outputs = forward(X)
        delta = (1 / (1 + np.exp(-outputs[-1])) - y) / len(X)
        grad_W, grad_b = [], []
        for i in reversed(range(len(W))):
            if i < len(relu):
                delta = delta * ((outputs[i + 1] > 0) if relu[i] else 1 - outputs[i + 1]**2)
            grad_W.insert(0, outputs[i].T @ delta)
            grad_b.insert(0, delta.sum(0))
            delta = delta @ W[i].T
        for p, g, mi, vi in zip(params, grad_W + grad_b, m, v):
            mi += 0.1 * (g - mi)
            vi += 0.001 * (g**2 - vi)
            p -= 0.05 * (mi / (1 - 0.9**epoch)) / (np.sqrt(vi / (1 - 0.999**epoch)) + 1e-8)
        if epoch in LOOKS:
            accuracy.append(np.mean((forward(X_val)[-1] > 0) == y_val))
    return accuracy


# --- the table: every distinct network is trained three times --------------
X, y = spirals(120)
X_val, y_val = spirals(200)
space = list(product(range(5), repeat=3))
networks = [tuple(op for op in arch if op > 0) for arch in space]      # a skipped slot disappears
table = {net: np.array([train([OPERATIONS[op] for op in net]) for _ in range(3)])
         for net in dict.fromkeys(networks)}
seen = np.array([table[net][0] for net in networks])                   # (125, looks): what a search sees
quality = np.array([table[net][1:, -1].mean() for net in networks])    # average of two fresh trainings


# --- search strategies: yield (cost so far, best architecture so far) ------
def random_search():
    tried = dict.fromkeys(networks[i] for i in rng.permutation(125))
    best = None
    for cost, net in enumerate(tried, 1):
        i = networks.index(net)
        best = i if best is None or seen[i, -1] > seen[best, -1] else best
        yield cost, best


def evolution():
    population, tried, best = [], set(), None
    for _ in range(300):
        if len(population) < POPULATION:
            i = int(rng.integers(125))
        else:                                  # copy the best of a random few and change one slot
            parent = max((population[k] for k in rng.integers(len(population), size=TOURNAMENT)),
                         key=lambda k: seen[k, -1])
            child = list(space[parent])
            child[rng.integers(3)] = int(rng.integers(5))
            i = space.index(tuple(child))
        population = (population + [i])[-POPULATION:]     # the oldest member leaves, not the worst
        tried.add(networks[i])
        best = i if best is None or seen[i, -1] > seen[best, -1] else best
        yield len(tried), best


def successive_halving():
    cost, best = 0.0, None
    while True:
        group, epochs = rng.permutation(125)[:BRACKET], 0
        for look in range(FIRST_LOOK, 4):      # train the survivors further, keep the better half
            cost += len(group) * (LOOKS[look] - epochs) / LOOKS[-1]
            epochs = LOOKS[look]
            group = group[np.argsort(-seen[group, look], kind="stable")]
            group = group[:(len(group) + 1) // 2] if look < 3 else group
        best = group[0] if best is None or seen[group[0], -1] > seen[best, -1] else best
        yield cost, best


def average_result(strategy):
    """Expected score seen and real quality of the pick, for every budget."""
    total = np.zeros((MAX_BUDGET + 1, 2))
    for _ in range(SEARCHES):
        path = np.full((MAX_BUDGET + 1, 2), np.nan)
        for cost, best in strategy():
            if cost > MAX_BUDGET:
                break
            path[int(np.ceil(cost)):] = seen[best, -1], quality[best]
        total += path
    return total / SEARCHES


def rank_correlation(a, b):
    ranks = [np.searchsorted(np.sort(v), v, "left") + np.searchsorted(np.sort(v), v, "right") for v in (a, b)]
    return np.corrcoef(ranks)[0, 1]


strategies = {"random search": random_search, "evolution": evolution,
              "successive halving": successive_halving}
results = {name: average_result(s) for name, s in strategies.items()}

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9.5, 7), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.5])
for first, ax in enumerate(top.subplots(1, 5, sharey=True)):
    image = ax.imshow(seen[first * 25:(first + 1) * 25, -1].reshape(5, 5), vmin=0.5, vmax=1)
    ax.set(title=f"1st: {LABELS[first]}", xlabel="3rd layer", xticks=range(5), yticks=range(5),
           yticklabels=LABELS)
    ax.set_xticklabels(LABELS, rotation=90)
    ax.grid(False)
top.colorbar(image, ax=top.axes, label="validation accuracy", shrink=0.8)
left, right = bottom.subplots(1, 2, width_ratios=[1, 1.5])
corr = rank_correlation(seen[:, FIRST_LOOK], seen[:, -1])
left.plot(seen[:, FIRST_LOOK], seen[:, -1], "o", ms=4, alpha=0.6)
left.set(title=f"early look: rank correlation {corr:.2f}",
         xlabel=f"accuracy after {LOOKS[FIRST_LOOK]} epochs",
         ylabel=f"accuracy after {LOOKS[-1]} epochs")
for (name, values), color in zip(results.items(), ["C3", "C2", "C6"]):
    right.plot(values[:, 0], color=color, label=name)
    right.plot(values[:, 1], "--", color=color)
right.plot([], [], "--", color="0.5", label="the same pick, trained again")
right.set(title=f"accuracy of the pick (average of {SEARCHES} searches)", xlabel="budget in full trainings",
          ylim=(0.78, 1.005))
right.legend(loc="lower right")

print(f"average architecture {quality.mean():.1%}, best {quality.max():.1%} (retrained)")
print(f"after {BUDGET} trainings     score seen    trained again")
for name, values in results.items():
    print(f"  {name:<20}{values[BUDGET, 0]:>11.1%}{values[BUDGET, 1]:>16.1%}")
plt.show()
