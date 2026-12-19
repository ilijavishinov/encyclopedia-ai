"""Explaining the predictions of a graph neural network.

Hides small houses in a random graph, trains a GNN to recognise the parts of a
house, and asks three methods which links a prediction depends on.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "GNNExplainer"    # GNNExplainer, gradient, leave one out (for the two upper plots)
TRAINED = True             # False: explain a network with random weights
TOP = 6                    # links in the explanation
PRICE = 0.05               # price per link, lambda
NODE = None                # node to explain: 0-39 random network, 40-99 houses; None: pick a clear example
SEED = 0
HIDDEN, LAYERS, ROLES = 16, 3, ["random network", "roof", "middle", "ground floor"]

rng = np.random.default_rng(SEED)


def make_graph():
    """A random network in which popular nodes get more links, plus 12 attached houses and 6 stray links."""
    links, ends = {(0, 1), (0, 2), (1, 2)}, [0, 1, 0, 2, 1, 2]
    for v in range(3, 40):
        for u in set(rng.choice(ends, 2)):
            links.add((int(u), v))
            ends += [int(u), v]
    role, house = [0] * 40, [-1] * 40
    for h in range(12):
        a = len(role)
        links |= {(a + i, a + j) for i, j in [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4)]}
        links.add((int(rng.integers(40)), a + 3))
        role += [1, 2, 2, 3, 3]
        house += [h] * 5
    goal = len(links) + 6
    while len(links) < goal:
        i, j = sorted(map(int, rng.integers(0, len(role), 2)))
        if i != j and (house[i] < 0 or house[i] != house[j]):
            links.add((i, j))
    return np.array(sorted(links)), np.array(role), np.array(house)


def softmax(z):
    p = np.exp(z - z.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def forward(P):
    """Each layer sums over a node and its neighbours; all layers feed the final scores."""
    H, inputs, outputs = np.ones((len(P), 1)), [], []
    for w in W[:-1]:
        inputs.append(np.c_[P @ H, np.ones(len(P))])
        H = np.maximum(inputs[-1] @ w, 0)
        outputs.append(H)
    features = np.c_[(*outputs, np.ones(len(P)))]
    return features @ W[-1], inputs, outputs, features


def backward(P, delta, inputs, outputs, features):
    """Gradients for the weights and for every entry of the matrix P."""
    grads, grad_P, back = [features.T @ delta], np.zeros_like(P), 0
    into = delta @ W[-1][:-1].T
    for layer in reversed(range(LAYERS)):
        d = (into[:, layer * HIDDEN:(layer + 1) * HIDDEN] + back) * (outputs[layer] > 0)
        grads.insert(0, inputs[layer].T @ d)
        d = d @ W[layer][:-1].T
        grad_P += d @ (outputs[layer - 1] if layer else np.ones((len(P), 1))).T
        back = P.T @ d
    return grads, grad_P


def adam(params, grads, state, t, rate):
    for p, g, (m, s) in zip(params, grads, state):
        m += 0.1 * (g - m)
        s += 0.001 * (g**2 - s)
        p -= rate * m / (1 - 0.9**t) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)


# --- explanations -------------------------------------------------------
def neighbourhood(v):
    """The part of the graph within 3 hops of v; v itself comes first."""
    distance = np.full(n, 99)
    distance[v] = 0
    for hop in range(1, LAYERS + 1):
        distance[(graph[distance < hop].sum(0) > 0) & (distance == 99)] = hop
    nodes = np.argsort(distance, kind="stable")[:(distance < 99).sum()]
    place = np.full(n, -1)
    place[nodes] = np.arange(len(nodes))
    inside = np.flatnonzero(distance[links].min(1) < LAYERS)
    inside = inside[(place[links[inside]] >= 0).all(1)]
    return inside, place[links[inside]], len(nodes)


def masked(pairs, size, w):
    P = np.eye(size) * 0.3
    P[pairs[:, 0], pairs[:, 1]] = P[pairs[:, 1], pairs[:, 0]] = 0.3 * w
    return P


def probability(pairs, size, w, answer):
    return softmax(forward(masked(pairs, size, w))[0][0])[answer]


def link_gradient(pairs, size, w, answer):
    """How -log p(answer) of the first node reacts to the strength of each link."""
    P = masked(pairs, size, w)
    scores, *rest = forward(P)
    delta = np.zeros_like(scores)
    delta[0] = softmax(scores[0])
    delta[0, answer] -= 1
    g = backward(P, delta, *rest)[1]
    return 0.3 * (g[pairs[:, 0], pairs[:, 1]] + g[pairs[:, 1], pairs[:, 0]])


def importance(method, pairs, size, answer):
    k = len(pairs)
    if method == "random":
        return rng.random(k)
    if method == "gradient":
        return abs(link_gradient(pairs, size, np.ones(k), answer))
    if method == "leave one out":
        return np.array([-probability(pairs, size, 1 - np.eye(k)[e], answer) for e in range(k)])
    mask, state = rng.normal(1, 0.1, k), [(np.zeros(k), np.zeros(k))]
    for t in range(1, 151):                          # GNNExplainer: one dimmer per link
        w = 1 / (1 + np.exp(-mask))
        g = link_gradient(pairs, size, w, answer) + PRICE - 0.1 * mask / k    # last term: be decisive
        adam([mask], [g * w * (1 - w)], state, t, 0.1)
    return 1 / (1 + np.exp(-mask))


# --- train --------------------------------------------------------------
links, role, house = make_graph()
n = len(role)
graph = np.zeros((n, n))
graph[links[:, 0], links[:, 1]] = graph[links[:, 1], links[:, 0]] = 1
P = 0.3 * (graph + np.eye(n))
is_train = rng.random(n) < 0.8
W = [np.r_[rng.normal(0, np.sqrt(2 / (a + HIDDEN)), (a, HIDDEN)), np.zeros((1, HIDDEN))]
     for a in [1, HIDDEN, HIDDEN]]
W.append(rng.normal(0, 0.1, (LAYERS * HIDDEN + 1, 4)))
state = [(np.zeros_like(w), np.zeros_like(w)) for w in W]
for t in range(1, 601 if TRAINED else 1):
    scores, *rest = forward(P)
    delta = (softmax(scores) - np.eye(4)[role]) * is_train[:, None] / is_train.sum()
    adam(W, [g + 1e-4 * w for g, w in zip(backward(P, delta, *rest)[0], W)], state, t, 0.01)
p = softmax(forward(P)[0])
guess = p.argmax(1)

# --- score all methods on all correctly recognised house nodes -----------
METHODS = ["GNNExplainer", "gradient", "leave one out", "random"]
right = np.flatnonzero((house >= 0) & (guess == role))
in_house, sufficient = np.zeros((2, len(METHODS), len(right)))
for c, v in enumerate(right):
    inside, pairs, size = neighbourhood(v)
    true = (house[links[inside]] == house[v]).all(1)
    for r, method in enumerate(METHODS):
        top = np.argsort(-importance(method, pairs, size, guess[v]), kind="stable")[:6]
        in_house[r, c] = true.mean() if method == "random" else true[top].mean()
        sufficient[r, c] = probability(pairs, size, np.isin(np.arange(len(pairs)), top), guess[v])

if NODE is None:                                     # a middle node with a clear explanation
    good = right[role[right] == 2]
    NODE = good[np.argmax([in_house[0, right == v] + sufficient[0, right == v] for v in good])]
inside, pairs, size = neighbourhood(NODE)
order = np.argsort(-importance(METHOD, pairs, size, guess[NODE]), kind="stable")
position = np.argsort(order)
ks = np.arange(min(20, len(order)) + 1)
keep = [probability(pairs, size, position < k, guess[NODE]) for k in ks]
drop = [probability(pairs, size, position >= k, guess[NODE]) for k in ks]

# --- draw ---------------------------------------------------------------
X = np.c_[np.cos(0.52 * house + 0.1 * np.arange(n)), np.sin(0.52 * house + 0.1 * np.arange(n))]
turn = 2.4 * np.arange(40)
X[:40] = 0.1 * np.sqrt(np.arange(40))[:, None] * np.c_[np.cos(turn), np.sin(turn)]
for _ in range(300):                                 # nodes repel each other, links pull them together
    D = X[:, None] - X
    push = 0.004 * D / ((D**2).sum(-1, keepdims=True) + 1e-3)
    force = push.sum(1) - 0.035 * (graph[..., None] * D).sum(1)
    X += np.clip(force - [0.005, 0.015] * X, -0.06, 0.06)
fig, ax = plt.subplot_mosaic([["graph", "graph"], ["curve", "bars"]], figsize=(9.5, 8.5),
                             height_ratios=[1.5, 1], layout="constrained")
a = ax["graph"]
best = set(inside[order[:TOP]])
for e, (i, j) in enumerate(links):
    if e in best:
        a.plot(*X[[i, j]].T, color="C1", lw=6, zorder=1)
    a.plot(*X[[i, j]].T, color="0.5", lw=1.6 if e in inside else 0.5, zorder=1)
    if house[i] == house[j] == house[NODE] >= 0:
        a.plot(*X[[i, j]].T, "k:", lw=2, zorder=2)
for r, color in enumerate(["C0", "C3", "C2", "C6"]):
    a.scatter(*X[guess == r].T, s=35, color=color, zorder=3, label=f"predicted: {ROLES[r]}")
a.scatter(*X[NODE], s=230, facecolor="none", edgecolor="k", lw=2, zorder=4)
a.set_title(f"{METHOD}: the {TOP} most important links (orange), true house (dotted)")
a.legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, 0.02))
a.axis("off")
ax["curve"].plot(ks, keep, label="keep only the top k links")
ax["curve"].plot(ks, drop, color="C7", label="remove the top k links")
ax["curve"].axvline(TOP, color="k", ls=":")
ax["curve"].set(title=f"node {NODE}: probability of '{ROLES[guess[NODE]]}'", xlabel="links k",
                ylim=(-0.02, 1.05))
ax["curve"].legend()
at = np.arange(len(METHODS))
ax["bars"].bar(at - 0.2, in_house.mean(1), 0.38, color="0.5", label="top 6 links that lie in the true house")
ax["bars"].bar(at + 0.2, sufficient.mean(1), 0.38, color="C0", label="p(same answer) with only these 6")
ax["bars"].set(title=f"average over {len(right)} house nodes", xticks=at, xticklabels=METHODS, ylim=(0, 1.35))
ax["bars"].legend()

print(f"network: {(guess == role)[is_train].mean():.0%} right on training nodes, "
      f"{(guess == role)[~is_train].mean():.0%} on the others")
print(f"node {NODE}: predicted '{ROLES[guess[NODE]]}' with {p[NODE, guess[NODE]]:.0%},"
      f" {len(pairs)} links within 3 hops")
print(f"  only the top {TOP} links: {keep[min(TOP, ks[-1])]:.0%},"
      f"  without them: {drop[min(TOP, ks[-1])]:.0%}\n")
print(f"{'method':<16}{'in the house':>13}{'sufficient':>12}")
for method, a, b in zip(METHODS, in_house.mean(1), sufficient.mean(1)):
    print(f"{method:<16}{a:>13.0%}{b:>12.0%}")
plt.show()
