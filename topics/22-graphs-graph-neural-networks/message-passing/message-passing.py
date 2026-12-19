"""Message passing: message, aggregate, update.

Runs six hand-written message passing rules on the small road network of the
page. They differ only in three functions: what is sent, how the letterbox is
combined, and how a node updates its value.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
RULE = "path"        # path, walks, mean, max, pagerank, order
ROUNDS = 3           # rounds shown in the drawing
RECEIVER = "H"       # node whose letterbox is opened
SHUFFLE_SEED = None  # an integer shuffles the order in every letterbox

NAMES = "ABCDEFGHIJ"
N, MAX_ROUNDS = len(NAMES), 12
START = np.array([3, 8, 1, 5, 9, 2, 6, 4, 7, 6], float)
POSITION = np.array([[0.06, 0.55], [0.22, 0.88], [0.26, 0.3], [0.42, 0.62], [0.5, 0.95],
                     [0.5, 0.12], [0.64, 0.42], [0.72, 0.8], [0.82, 0.14], [0.95, 0.56]])
ROADS = [(0, 1, 4), (0, 2, 3), (1, 3, 3), (1, 4, 5), (2, 3, 4), (2, 5, 4), (3, 6, 2), (4, 7, 4),
         (5, 6, 5), (6, 7, 3), (6, 8, 3), (7, 9, 4), (8, 9, 2), (5, 8, 6)]


def in_order(messages):
    """Depends on which message is read first: exactly what an aggregator must not do."""
    return sum(m * 0.5 ** (i + 1) for i, m in enumerate(messages))


# start values, message(h_u, edge, degree_u), combine(messages), update(h_v, combined)
RULES = {
    "path": (np.where(np.arange(N) == 0, 0, np.inf), lambda h, e, d: h + e, min, min),
    "walks": (np.ones(N), lambda h, e, d: h, sum, lambda h, m: m),
    "mean": (START, lambda h, e, d: h, np.mean, lambda h, m: (h + m) / 2),
    "max": (START, lambda h, e, d: h, max, max),
    "pagerank": (np.full(N, 1 / N), lambda h, e, d: h / d, sum, lambda h, m: 0.15 / N + 0.85 * m),
    "order": (START, lambda h, e, d: h, in_order, lambda h, m: (h + m) / 2),
}
start, message, combine, update = RULES[RULE]

# --- one letterbox per node: (sender, edge length) ----------------------
inbox = [[] for _ in range(N)]
for a, b, length in ROADS:
    inbox[a].append((b, length))
    inbox[b].append((a, length))
rng = np.random.default_rng(SHUFFLE_SEED)
for box in inbox:
    box.sort()
    if SHUFFLE_SEED is not None:
        rng.shuffle(box)


def letters(v, h):
    """All messages that node v receives when the current values are h."""
    return [message(h[u], e, len(inbox[u])) for u, e in inbox[v]]


# --- message passing: every node uses the same three functions ----------
history = [np.array(start, float)]
for _ in range(MAX_ROUNDS + 1):
    h = history[-1]
    history.append(np.array([update(h[v], combine(letters(v, h))) for v in range(N)], float))
history = np.array(history)
now, v = history[ROUNDS], NAMES.index(RECEIVER)
mail = letters(v, now)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["graph", "graph"], ["box", "time"]], figsize=(9, 7.5),
                             height_ratios=[1.5, 1], layout="constrained")


def text(x):
    return "∞" if np.isinf(x) else f"{x:.3f}" if RULE == "pagerank" else f"{x:.4g}"


g = ax["graph"]
for a, b, length in ROADS:
    mine = v in (a, b)
    g.plot(*POSITION[[a, b]].T, color="C0" if mine else "0.6", lw=3 if mine else 1.3, zorder=1)
    if RULE == "path":
        g.text(*POSITION[[a, b]].mean(0), length, ha="center", va="center", color="0.35", fontsize=9,
               bbox=dict(fc="white", ec="none", pad=1))
finite = np.isfinite(now)
g.scatter(*POSITION[~finite].T, s=750, color="white", edgecolor="0.6", zorder=2)
g.scatter(*POSITION[finite].T, s=750, c=now[finite], cmap="Blues", edgecolor="0.6", zorder=2,
          vmin=now[finite].min(), vmax=2 * now[finite].max() - now[finite].min() + 1e-9)
g.scatter(*POSITION[v], s=750, facecolor="none", edgecolor="C0", lw=3, zorder=3)
for i, (x, y) in enumerate(POSITION):
    g.text(x, y, text(now[i]), ha="center", va="center", weight="bold", fontsize=9, zorder=4)
    g.text(x - 0.035, y + 0.05, NAMES[i], weight="bold")
g.set(title=f"values after round {ROUNDS}: {RULE}", ylim=(0, 1.08))
g.axis("off")

labels = [f"from {NAMES[u]}" for u, _ in inbox[v]] + ["combined", "old value", "new value"]
values = [*mail, combine(mail), now[v], history[ROUNDS + 1][v]]
colors = ["C0"] * len(mail) + ["C1", "0.6", "C2"]
heights = [x if np.isfinite(x) else 0 for x in values]
ax["box"].bar(range(len(values)), heights, color=colors)
for i, (x, height) in enumerate(zip(values, heights)):
    ax["box"].text(i, height, text(x), ha="center", va="bottom", fontsize=9, weight="bold")
ax["box"].set_xticks(range(len(values)), labels, rotation=30, ha="right")
ax["box"].set_title(f"letterbox of {RECEIVER} in round {ROUNDS + 1}")
ax["box"].margins(y=0.12)

shown = np.where(np.isfinite(history), history, np.nan)[:MAX_ROUNDS + 1]
others = [i for i in range(N) if i != v]
lines = ax["time"].plot(shown[:, others], color="0.6", lw=1)
lines[0].set_label("other nodes")
ax["time"].plot(shown[:, v], color="C0", lw=2.5, label=RECEIVER)
ax["time"].axvline(ROUNDS, color="k", ls="--", lw=1)
ax["time"].set(title="every node over time", xlabel="round", yscale="log" if RULE == "walks" else "linear")
ax["time"].legend()

settled = next((t for t in range(MAX_ROUNDS + 1) if np.allclose(history[t], history[t + 1], rtol=1e-3, atol=0)), None)
print(f"rule                 {RULE}")
print(f"messages per round   {2 * len(ROADS)}")
for t in sorted({0, 1, ROUNDS, MAX_ROUNDS}):
    print(f"after round {t:<8} " + " ".join(f"{NAMES[i]}={text(x)}" for i, x in enumerate(history[t])))
print(f"settled after round  {settled if settled is not None else 'more than ' + str(MAX_ROUNDS)}")
plt.show()
