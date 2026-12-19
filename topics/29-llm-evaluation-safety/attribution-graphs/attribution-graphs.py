"""Circuits & attribution graphs: following a thought through the network.

A small hand-wired network answers "the capital of the state containing Dallas is ...". The script draws
who pushed whom, cuts away what has little influence, and tests the story by switching features off.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TOWN = "Dallas"            # Dallas, Oakland, Seattle, Miami
PUT_IN = None              # exchange the state inside the network: None, "California", "Washington", ...
SWITCH_OFF = ["Texas"]     # features to switch off in the test, for example ["say a capital"]
KEEP = 0.8                 # share of the influence that stays in the graph
CLUTTER = 0.08             # size of the random extra connections (page: 0 to 0.2)
SEED = 1

PLACES = {"Dallas": ("Texas", "Austin"), "Oakland": ("California", "Sacramento"),
          "Seattle": ("Washington", "Olympia"), "Miami": ("Florida", "Tallahassee")}
STATES, CAPITALS = [s for s, _ in PLACES.values()], [c for _, c in PLACES.values()]
LAYERS = [["capital", "state", "containing", *PLACES, "is"],
          ["word capital", "word state", "inside of", *(f"city {t}" for t in PLACES),
           "football", "harbour", "TV series", "name next"],
          ["say a capital", *STATES, "geography", "big cities", "sports"],
          [*(f"say {c}" for c in CAPITALS), "say a city", "say a name"],
          [*(f"{c}!" for c in CAPITALS), "Houston!", "Dallas!", "the!"]]        # answers end with "!"
names = [n for layer in LAYERS for n in layer]
index = {n: i for i, n in enumerate(names)}
level = np.array([l for l, layer in enumerate(LAYERS) for _ in layer])
N, answers = len(names), np.flatnonzero(level == 4)

# --- the wiring: W[s, t] is the weight from s to t ---------------------------
wires = [("capital", "word capital", 1.15), ("state", "word state", 1.15), ("containing", "inside of", 1),
         ("is", "name next", 1), ("Dallas", "football", 0.9), ("Dallas", "TV series", 0.7),
         ("Oakland", "harbour", 0.8), ("Seattle", "harbour", 0.8), ("Miami", "harbour", 0.8),
         ("word capital", "say a capital", 1.1),
         ("word capital", "geography", 0.4), ("word state", "geography", 0.5),
         ("inside of", "geography", 0.3), ("football", "sports", 1),
         ("geography", "say a city", 0.4), ("big cities", "say a city", 0.6),
         ("name next", "say a name", 0.9), ("Texas", "Houston!", 1.2), ("say a city", "Houston!", 0.8),
         ("say a city", "Dallas!", 0.6), ("city Dallas", "Dallas!", 1), ("say a name", "the!", 0.6)]
for town, (state, capital) in PLACES.items():
    wires += [(town, f"city {town}", 1.2), (f"city {town}", state, 0.95), ("word state", state, 0.15),
              (state, f"say {capital}", 1.6), ("say a capital", f"say {capital}", 0.85),  # the two-step path
              (f"say {capital}", f"{capital}!", 4.2), (state, f"{capital}!", 0.9),
              (f"city {town}", f"{capital}!", 0.5),                                   # the shortcut
              (f"city {town}", "big cities", 0.5), ("say a city", f"{capital}!", 0.4)]
rng = np.random.default_rng(SEED)
W = CLUTTER * rng.normal(size=(N, N)) * (level[:, None] < level[None, :])
for s, t, w in wires:
    W[index[s], index[t]] += w
offset = np.array([0, -0.15, -0.2, -0.2, 0])[level]
offset[[index[f"say {c}"] for c in CAPITALS]] = -1.2           # needs the state AND "say a capital"


def run(off=(), put=None):
    """Activations of all features. off: features held at 0; put: features held at a value."""
    a = np.zeros(N)
    for l in range(5):
        here = level == l
        if l == 0:
            a[here] = [n in ("capital", "state", "containing", "is", TOWN) for n in LAYERS[0]]
        else:
            total = a @ W[:, here] + offset[here]
            a[here] = total if l == 4 else np.maximum(total, 0)
        for i in off:
            a[i] = 0 if level[i] == l else a[i]
        for i, value in (put or {}).items():
            a[i] = value if level[i] == l else a[i]
    p = np.exp(1.4 * a[answers])
    return a, p / p.sum()


untouched, p_untouched = run()
state, put = index[PLACES[TOWN][0]], {}
if PUT_IN:
    put = {state: 0, index[PUT_IN]: untouched[state]}
a, p = run(put=put)
target = answers[p.argmax()]

# --- the graph -----------------------------------------------------------------
A = (a[:, None] * W).T                                         # A[t, s]: how much s pushes t
A[(a == 0) & (level < 4)] = 0                                  # silent features have no explanation
A[list(put)] = 0
shares = np.abs(A) / np.maximum(np.abs(A).sum(1, keepdims=True), 1e-12)
influence = (np.linalg.inv(np.eye(N) - shares) - np.eye(N))[target]           # over all paths
predicted = (np.linalg.inv(np.eye(N) - W.T * ((a > 0) | (level == 4))[:, None]) - np.eye(N))[target] * a
inner = np.flatnonzero((a > 0) & (level < 4))
ranked = inner[np.argsort(-influence[inner])]
enough = np.searchsorted(influence[ranked].cumsum(), KEEP * influence[inner].sum()) + 1
kept = ranked[:enough]

# --- tests: switch features off -------------------------------------------------
measured = {i: a[target] - run([i], {k: v for k, v in put.items() if k != i})[0][target] for i in inner}
p_only_kept = run(np.setdiff1d(inner, kept), put)[1]
switched = [index[n] for n in SWITCH_OFF if n in index]
p_test = run(switched, put)[1]

# --- draw ----------------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["graph", "graph"], ["answers", "check"]], figsize=(9.5, 9),
                             height_ratios=[1.6, 1], layout="constrained")
x = np.zeros(N)
for l in range(5):
    row = [i for i in range(N) if level[i] == l and (i in kept or i == target)]
    x[row] = (np.arange(len(row)) + 0.5) / max(len(row), 1)
points = [*kept, target]
for t in points:
    for s in points:
        if shares[t, s] > 0.05:
            ax["graph"].plot([x[s], x[t]], [level[s], level[t]], color="C0" if A[t, s] > 0 else "C7",
                             alpha=0.6, lw=0.5 + 7 * abs(A[t, s]) / np.abs(A[target]).max(), zorder=1)
for i in points:
    edge = "C2" if i == target else "0.5" if level[i] == 0 else "C0"
    ax["graph"].text(x[i], level[i], names[i].strip("!"), ha="center", va="center", weight="bold", zorder=2,
                     bbox=dict(boxstyle="round,pad=0.4", fc="w", ec=edge))
ax["graph"].set(title=f"{len(kept)} of {len(inner)} active features make up {KEEP:.0%} of the influence",
                xlim=(0, 1), ylim=(-0.4, 4.4), xticks=[], yticks=range(5),
                yticklabels=["words", "layer 1", "layer 2", "layer 3", "answer"])
ax["graph"].grid(False)
place = np.arange(len(answers))
ax["answers"].barh(place - 0.2, p_untouched, 0.38, color="0.6", label="untouched")
ax["answers"].barh(place + 0.2, p_test, 0.38, color="C2", label="switched off: " + (", ".join(SWITCH_OFF) or "nothing"))
ax["answers"].set(title="what does it answer?", xlabel="probability", yticks=place,
                  yticklabels=[n.strip("!") for n in LAYERS[4]])
ax["answers"].invert_yaxis()
ax["answers"].legend(loc="lower right")
loss = np.array([measured[i] for i in inner])
ax["check"].axline((0, 0), slope=1, color="0.5", ls="--")
ax["check"].scatter(predicted[inner], loss, color=np.where(np.isin(inner, kept), "C0", "0.6"), zorder=3)
for j, i in enumerate(kept[:4]):
    ax["check"].annotate(names[i], (predicted[i], measured[i]), xytext=(-6, 4 if j % 2 else -11),
                         textcoords="offset points", ha="right", fontsize=8)
ax["check"].set(title="loss of the answer's score if switched off", xlabel="predicted by the graph",
                ylabel="measured")

print(f"the capital of the state containing {TOWN} is: {names[target].strip('!')} ({p.max():.0%})"
      + (f", with {PUT_IN} put in" if PUT_IN else ""))
print("influence: " + ", ".join(f"{names[i]} {influence[i]:.0%}" for i in kept))
print(f"only these {len(kept)} points running: {names[target].strip('!')} {p_only_kept[p.argmax()]:.0%}")
print(f"switched off {', '.join(SWITCH_OFF) or 'nothing'}: {names[target].strip('!')} {p_test[p.argmax()]:.0%}")
plt.show()
