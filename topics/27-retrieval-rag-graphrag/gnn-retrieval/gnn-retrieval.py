"""GNN-based retrieval: GNN-RAG and G-Retriever.

Trains a small question-gated graph network on random sports leagues, so that a drop of dye
placed on a player flows to the answer, and cuts out the best connected piece of one league.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
QUESTION = 5        # row of QUESTIONS
PLAYER = 0          # 0 to 3: Dana Wolfe, Kai Moreau, Lior Finn, Sena Ito
LAYERS = 3          # 1 to 3: how many hops the network can reach
NOISE = 0.6         # how much the wording of a question varies
TOP_K = 5           # G-Retriever: this many nodes and links get a prize
LINK_COST = 2.0     # G-Retriever: cost of each link that is used
STEPS = 300
SEED = 7
PRIZE_SEED = 3      # noise in the text similarities; about half of the draws prefer a wrong country

RELATIONS = ["plays for", "born in", "coached by", "based in", "located in", "(stay)"]
QUESTIONS = [("Which team does X play for?", [0], "team"), ("Where was X born?", [1], "city"),
             ("Where is the team of X based?", [0, 3], "city"), ("Who coaches the team of X?", [0, 2], "person"),
             ("In which country was X born?", [1, 4], "country"),
             ("In which country is the team of X based?", [0, 3, 4], "country"),
             ("Where was the coach of X's team born?", [0, 2, 1], "city")]
NAMES = ["Dana Wolfe", "Kai Moreau", "Lior Finn", "Sena Ito", "Falcons", "Otters", "Comets", "Ruth Adler", "Bo Tran",
         "Pellmar", "Kestrel", "Brightwater", "Saro", "Orvania", "Marrow Isles", "Thule Coast"]
KIND = ["person"] * 4 + ["team"] * 3 + ["person"] * 2 + ["city"] * 4 + ["country"] * 3
XY = np.array([(0.9, 5.3), (0.9, 3.8), (0.9, 2.2), (0.9, 0.7), (3.4, 5.1), (3.4, 3.1), (3.4, 1.1), (5.1, 4.3), (5.1, 1.9),
               (7, 5.5), (7, 3.9), (7, 2.4), (7, 0.7), (9.3, 4.8), (9.3, 2.9), (9.3, 1.1)])
LEAGUE = np.array([(0, 0, 4), (1, 0, 5), (2, 0, 5), (3, 0, 6), (0, 1, 11), (1, 1, 9), (2, 1, 10), (3, 1, 12), (4, 2, 7),
                   (5, 2, 7), (6, 2, 8), (4, 3, 9), (5, 3, 11), (6, 3, 12), (7, 1, 11), (8, 1, 10), (9, 4, 13),
                   (10, 4, 13), (11, 4, 14), (12, 4, 15)])          # (from, relation, to)
rng = np.random.default_rng(SEED)
code = rng.normal(0, 0.25, (3, 5, 16))   # stand-in for a language model: one code per (position, relation)


def question_vector(path):
    return sum(code[h, r] for h, r in enumerate(path)) + NOISE * rng.normal(0, 0.25, 16)


def random_league():
    """12 players, 5 teams, 4 coaches, 8 cities, 4 countries, all linked at random."""
    blocks = [(0, 12, 0, 12, 5), (0, 12, 1, 21, 8), (12, 17, 2, 17, 4), (12, 17, 3, 21, 8),
              (17, 21, 1, 21, 8), (21, 29, 4, 29, 4)]
    return np.array([(u, r, first + rng.integers(n)) for a, b, r, first, n in blocks for u in range(a, b)])


def follow(links, node, path):
    for r in path:
        node = links[(links[:, 0] == node) & (links[:, 1] == r)][0, 2]
    return node


def message_passing(links, n, start, q, weights):
    """Every layer moves the dye along each link in proportion to how much the question cares about its relation."""
    h, gates = [np.eye(n)[start]], []
    for W in weights:
        gate = np.exp(W @ q - (W @ q).max())
        gate /= gate.sum()
        new = gate[-1] * h[-1]
        np.add.at(new, links[:, 2], gate[links[:, 1]] * h[-1][links[:, 0]])
        h.append(new)
        gates.append(gate)
    return h, gates


def gradient(links, h, gates, q, answer):
    """Backpropagate -log(dye on the answer) through the layers."""
    d = np.zeros(len(h[0]))
    d[answer] = -1 / h[-1][answer]
    grads = []
    for gate, before in zip(gates[::-1], h[-2::-1]):
        d_gate = np.zeros(6)
        np.add.at(d_gate, links[:, 1], d[links[:, 2]] * before[links[:, 0]])
        d_gate[-1] = d @ before
        grads.append(np.outer(gate * (d_gate - gate @ d_gate), q))
        back = gate[-1] * d
        np.add.at(back, links[:, 0], gate[links[:, 1]] * d[links[:, 2]])
        d = back
    return np.array(grads[::-1])


def example(i):
    links, path, player = random_league(), QUESTIONS[i % 7][1], rng.integers(12)
    return links, player, question_vector(path), follow(links, player, path), len(path)


def accuracy(weights):
    hits = [[], [], []]
    for links, player, q, answer, hops in test:
        hits[hops - 1].append(message_passing(links, 33, player, q, weights)[0][-1].argmax() == answer)
    return [np.mean(h) for h in hits]


# --- train with Adam, test on leagues the network has never seen ----------
test = [example(i) for i in range(210)]
weights, m, v, history = np.zeros((LAYERS, 6, 16)), 0, 0, []
for step in range(1, STEPS + 1):
    grad = np.zeros_like(weights)
    for i in rng.integers(0, 7, 16):
        links, player, q, answer, _ = example(i)
        h, gates = message_passing(links, 33, player, q, weights)
        if h[-1][answer] > 1e-12:              # otherwise the answer is out of reach
            grad += gradient(links, h, gates, q, answer) / 16
    m, v = 0.9 * m + 0.1 * grad, 0.999 * v + 0.001 * grad**2
    weights -= 0.05 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    if step % 10 == 0 or step == 1:
        history.append((step, *accuracy(weights)))

text, path, asked_kind = QUESTIONS[QUESTION]
h, gates = message_passing(LEAGUE, 16, PLAYER, question_vector(path), weights)
found, truth = h[-1].argmax(), follow(LEAGUE, PLAYER, path)


def shortest_path(goal):
    routes = {PLAYER: []}
    queue = [PLAYER]
    for u in queue:                            # breadth-first; the queue grows while we read it
        for i, (a, _, b) in enumerate(LEAGUE):
            if a == u and b not in routes:
                routes[b] = routes[u] + [i]
                queue.append(b)
    return routes.get(goal, [])


def steiner_tree(node_prize, link_prize, cost):
    """Exact answer for a tiny graph: try every connected set of nodes."""
    best = (-np.inf, [], [])
    gain = link_prize - cost
    by_gain = sorted(range(len(LEAGUE)), key=lambda i: -gain[i])
    for members in range(1, 1 << 16):
        group, total, used = list(range(16)), 0.0, []
        for i in by_gain:
            a, _, b = ENDS[i]
            if members >> a & 1 and members >> b & 1 and (gain[i] > 0 or group[a] != group[b]):
                total += gain[i]
                used.append(i)
                if group[a] != group[b]:
                    old, new = group[a], group[b]
                    group = [new if g == old else g for g in group]
        inside = [n for n in range(16) if members >> n & 1]
        if len({group[n] for n in inside}) == 1:
            total += sum(node_prize[n] for n in inside)
            if total > best[0] + 1e-9:
                best = (total, inside, used)
    return best


def top_k_prizes(similarity):
    prize = np.zeros(len(similarity))
    prize[np.argsort(-similarity)[:TOP_K]] = np.arange(TOP_K, 0, -1)
    return prize


ENDS = LEAGUE.tolist()
noise = np.random.default_rng(PRIZE_SEED)
node_prize = top_k_prizes(np.array([2 * (i == PLAYER) + (KIND[i] == asked_kind and i != PLAYER) for i in range(16)])
                          + 0.3 * noise.normal(size=16))
link_prize = top_k_prizes(np.isin(LEAGUE[:, 1], path) + 0.5 * (LEAGUE[:, 0] == PLAYER)
                          + 0.3 * noise.normal(size=len(LEAGUE)))
value, inside, used = steiner_tree(node_prize, link_prize, LINK_COST)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(11, 7.6), layout="constrained", height_ratios=[1.5, 1])


def draw_league(a, chosen, size, labels, title):
    for i, (u, r, w) in enumerate(LEAGUE):
        on = i in chosen
        a.annotate("", XY[w], XY[u], arrowprops=dict(arrowstyle="->", color="C0" if on else "0.8", lw=2.5 if on else 1,
                                                     shrinkA=8, shrinkB=8))
        if on:
            a.text(*(XY[u] * 0.55 + XY[w] * 0.45), RELATIONS[r], color="C0", fontsize=8, ha="center",
                   bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    edge = ["C2" if n == truth else "C1" if n == PLAYER else "0.5" for n in range(16)]
    a.scatter(*XY.T, s=size, color=["C0" if s > 45 else "0.85" for s in size], edgecolor=edge, linewidth=2, zorder=3)
    for n in range(16):
        a.annotate(labels[n], XY[n], xytext=(0, 5 + np.sqrt(size[n]) / 2), textcoords="offset points", ha="center", fontsize=8)
    a.set(title=title, xticks=[], yticks=[], xlim=(-0.2, 10.3), ylim=(0.2, 6.2))
    a.grid(False)


dye = h[-1]
shares = [n + (f" {p:.0%}" if p > 0.02 else "") for n, p in zip(NAMES, dye)]
draw_league(ax[0, 0], shortest_path(found), 40 + 400 * dye, shares,
            "GNN-RAG: dye after the last layer, shortest path")
prized = [n + (f" +{p:.0f}" if p else "") for n, p in zip(NAMES, node_prize)]
draw_league(ax[0, 1], used, np.array([120 if n in inside else 40 for n in range(16)]), prized,
            f"G-Retriever: best connected piece (cost {LINK_COST} per link)")
ax[1, 0].imshow(np.array(gates), cmap="Blues", vmin=0, vmax=1, aspect="auto")
for t, r in np.ndindex(LAYERS, 6):
    ax[1, 0].text(r, t, f"{gates[t][r]:.2f}", ha="center", va="center", color="white" if gates[t][r] > 0.5 else "k")
ax[1, 0].set(title="what each layer listens to", xticks=range(6), xticklabels=RELATIONS, yticks=range(LAYERS),
             yticklabels=[f"layer {t + 1}" for t in range(LAYERS)])
ax[1, 0].grid(False)
history = np.array(history)
for hops, color in [(1, "C2"), (2, "C0"), (3, "C1")]:
    ax[1, 1].plot(history[:, 0], history[:, hops], color=color, label=f"{hops}-hop questions")
ax[1, 1].set(title="answer on top, unseen leagues", xlabel="training step", ylim=(0, 1.04))
ax[1, 1].legend(loc="lower right")

print(text.replace("X", NAMES[PLAYER]))
print(f"top candidate      {NAMES[found]} ({'right' if found == truth else 'wrong, it is ' + NAMES[truth]})")
steps = [f" -{RELATIONS[LEAGUE[i][1]]}-> {NAMES[LEAGUE[i][2]]}" for i in shortest_path(found)]
print("path for the LLM   " + NAMES[PLAYER] + "".join(steps))
print("unseen leagues     " + ", ".join(f"{k + 1}-hop {a:.0%}" for k, a in enumerate(history[-1, 1:])))
print(f"G-Retriever        {len(inside)} nodes, {len(used)} links, prizes minus cost = {value:g}, "
      f"answer {'inside' if truth in inside else 'missing'}")
plt.show()
