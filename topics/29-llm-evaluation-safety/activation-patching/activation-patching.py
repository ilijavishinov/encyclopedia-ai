"""Activation patching & causal tracing: where does the answer come from?

A small transformer, wired by hand, answers "The Space Needle is in the city of ...". One hidden state
is copied from a clean run into a corrupted run; the map shows which places bring the answer back.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CLEAN = "Space Needle"     # a key of LANDMARKS
CORRUPTED = "noise"        # noise, or another key of LANDMARKS
EXPERIMENT = "repair"      # repair (clean state into corrupted run) or damage (the other way round)
COPY = "state"             # state (whole hidden state), feedforward or attention (only what this part adds)
METRIC = "logits"          # logits (difference right - wrong) or probability
EXTRA_WIRING = 0.15        # random extra wiring in every layer (page: 0 to 0.6)
BACKUP_HEAD = False        # a spare head in layer 6
SEED = 1

LANDMARKS = {"Space Needle": "Seattle", "Space Center": "Houston", "Eiffel Tower": "Paris", "CN Tower": "Toronto"}
names, cities = list(LANDMARKS), list(LANDMARKS.values())
FIRST, SECOND = ["Space", "Eiffel", "CN"], ["Needle", "Center", "Tower"]
LAYERS, WORDS, DIM, CELLS = 6, 8, 34, 24
# parts of the hidden state: first word, word before me, second word, name, city, output, "a city is asked", rest
A, BEFORE, B, NAME, CITY, OUT = (slice(i, j) for i, j in [(0, 3), (3, 6), (6, 9), (9, 13), (13, 17), (17, 21)])
ASKED, REST = 21, slice(22, DIM)

rng = np.random.default_rng(SEED)
clutter = [(rng.normal(0, DIM**-0.5, (CELLS, DIM)), rng.normal(0, CELLS**-0.5, (CELLS, DIM)),
            rng.normal(0, DIM**-0.5, (DIM, DIM))) for _ in range(LAYERS)]
word_rest = {w: rng.normal(0, 0.5, DIM - 22) for w in "The Space Eiffel CN Needle Center Tower is in the city of".split()}
noise = rng.normal(0, 0.2, (2, DIM))
noise[:, BEFORE], noise[:, NAME.start:REST.start] = 0, 0       # noise only where word vectors live


def embed(name):
    words = f"The {CLEAN if name == 'noise' else name} is in the city of".split()
    h = np.zeros((WORDS, DIM))
    for t, w in enumerate(words):
        h[t, REST] = word_rest[w]
    h[1, A], h[2, B] = [w == words[1] for w in FIRST], [w == words[2] for w in SECOND]
    h[-1, ASKED] = 1
    if name == "noise":
        h[1:3] = noise
    return h


def fetch_city(h):
    """Attention: every word that asks for a city looks for a place where a city is written."""
    score = 10 * np.outer(h[:, ASKED], np.maximum(h[:, CITY], 0).sum(1))
    score[np.triu_indices(WORDS, 1)] = -np.inf
    attention = np.exp(score - score.max(1, keepdims=True))
    return attention / attention.sum(1, keepdims=True) @ h[:, CITY]


def run(h, patch=None):
    """patch = (part, layer, word, vector) overwrites one state, or what one part adds."""
    store = {}

    def keep(part, layer, value):
        if patch and patch[:2] == (part, layer):
            value = value.copy()
            value[patch[2]] = patch[3]
        store[part, layer] = value
        return value
    h = keep("state", 0, h)
    for layer in range(1, LAYERS + 1):
        K, V, Q = clutter[layer - 1]
        mean_so_far = h.cumsum(0) / np.arange(1, WORDS + 1)[:, None]
        attention = 0.5 * EXTRA_WIRING * mean_so_far @ Q.T
        if layer == 1:
            attention[1:, BEFORE] += h[:-1, A]                                  # look at the word before
        if layer == 5 or (layer == 6 and BACKUP_HEAD):
            city, gain = fetch_city(h), h[:, ASKED]
            if layer == 6:                                                      # only if it is not there yet
                gain = 0.7 * np.maximum(gain - np.maximum((city * h[:, OUT]).sum(1), 0), 0)
            attention[:, OUT] += gain[:, None] * city
        h = h + keep("attention", layer, attention)
        feedforward = EXTRA_WIRING * np.maximum(h @ K.T, 0) @ V
        if layer == 2:                                                          # both words must fit (AND)
            for f, name in enumerate(names):
                first, second = name.split()
                both = h[:, BEFORE][:, FIRST.index(first)] + h[:, B][:, SECOND.index(second)] - 1
                feedforward[:, NAME.start + f] += np.maximum(both, 0)
        if layer in (3, 4):                                                     # each adds half of the city
            feedforward[:, CITY] += 0.5 * np.maximum(h[:, NAME], 0)
        h = keep("state", layer, h + keep("feedforward", layer, feedforward))
    logits = 5 * h[-1, OUT]
    return logits, np.exp(logits) / np.exp(logits).sum(), store


right = names.index(CLEAN)


def score(logits):
    if METRIC == "probability":
        return np.exp(logits[right]) / np.exp(logits).sum()
    wrong = np.delete(logits, right).mean() if CORRUPTED == "noise" else logits[names.index(CORRUPTED)]
    return logits[right] - wrong


clean, corrupted = run(embed(CLEAN)), run(embed(CORRUPTED))
repair = EXPERIMENT == "repair"
base, source = (corrupted, clean) if repair else (clean, corrupted)
start = embed(CORRUPTED if repair else CLEAN)
first_layer = 0 if COPY == "state" else 1
effect = np.array([[score(run(start, (COPY, l, t, source[2][COPY, l][t]))[0]) - score(base[0]) for t in range(WORDS)]
                   for l in range(first_layer, LAYERS + 1)])
effect /= score(source[0]) - score(base[0])

# --- draw -------------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 8), height_ratios=[2, 1], layout="constrained")
top.imshow(effect, origin="lower", cmap="Blues" if repair else "Oranges", vmin=0, vmax=1.2, aspect="auto")
for (l, t), value in np.ndenumerate(effect):
    top.text(t, l, f"{value:.0%}".replace("-0%", "0%"), ha="center", va="center", color="w" if value > 0.6 else "k")
labels = ["words only"] + [f"layer {i}" for i in range(1, LAYERS + 1)]
top.set(title=f"{'recovery' if repair else 'damage'} when one place is {'repaired' if repair else 'damaged'}",
        xticks=range(WORDS), xticklabels=f"The {CLEAN} is in the city of".split(), yticks=range(len(effect)),
        yticklabels=labels[first_layer:])
top.grid(False)
for i, (run_name, result, color) in enumerate([("clean run", clean, "C2"), ("corrupted run", corrupted, "0.4")]):
    bottom.bar(np.arange(4) - 0.2 + 0.4 * i, result[1], 0.38, color=color, label=run_name)
bottom.set(title="answers", ylabel="probability", xticks=range(4), xticklabels=cities)
bottom.legend()

print(f"clean: {CLEAN} -> {cities[clean[1].argmax()]} ({clean[1].max():.0%})   corrupted: {CORRUPTED}, "
      f"best guess {cities[corrupted[1].argmax()]} ({corrupted[1].max():.0%})")
print(f"{EXPERIMENT}, {COPY}, {METRIC}: first word, second word, last word")
for l in reversed(range(len(effect))):
    print(f"  {labels[first_layer + l]:<11}" + "".join(f"{effect[l, t]:>7.0%}" for t in (1, 2, 7)))
plt.show()
