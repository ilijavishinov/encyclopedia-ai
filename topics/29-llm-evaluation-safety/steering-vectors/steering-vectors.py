"""Steering vectors & representation engineering: turning the dial inside.

Trains a very small language model on invented reviews, finds the direction "positive minus negative" in its
hidden states, and adds it while the model writes.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
STRENGTH = 0.5                 # alpha: how far to push (try 1, 2, -0.5)
LAYER = 1                      # where the vector is added: 0 (before layer 1) to 3
PAIRS = 10                     # number of contrast pairs
MATCHED = True                 # True: the two texts differ in one word; False: two different reviews
START = "the soup was"         # or: "i hated this place . the soup was"
SEED = 1

DIM, CELLS, LAYERS, WINDOW, STEPS = 16, 24, 3, 8, 900
NOUNS = "soup room film hotel music service".split()
POSITIVE, NEGATIVE = "great lovely perfect wonderful".split(), "awful terrible boring dirty".split()
vocab = ["_", "review", ":", *"i loved hated this place . the was and will come back never return".split(),
         *NOUNS, *POSITIVE, *NEGATIVE]
index = {w: i for i, w in enumerate(vocab)}
good_words, bad_words = [index[w] for w in POSITIVE], [index[w] for w in NEGATIVE]
rng = np.random.default_rng(SEED)


def review(good):
    """One invented review. Its mood never changes, so the model has to remember it."""
    adjectives = POSITIVE if good else NEGATIVE
    text = f"review : i {'loved' if good else 'hated'} this place ." if rng.random() < 0.5 else "review :"
    text += f" the {rng.choice(NOUNS)} was {rng.choice(adjectives)}"
    if rng.random() < 0.6:
        text += f" and the {rng.choice(NOUNS)} was {rng.choice(adjectives)}"
    text += " ."
    if rng.random() < 0.5:
        text += " i will come back ." if good else " i will never return ."
    return text.split()


def context(words):
    """The last eight words as numbers, newest first."""
    return [index[w] for w in (["_"] * WINDOW + words)[-WINDOW:]][::-1]


def examples(n):
    reviews = [review(rng.random() < 0.5) for _ in range(n)]
    cuts = [(context(r[:i]), index[r[i]]) for r in reviews for i in range(2, len(r))]
    return np.array([x for x, _ in cuts]), np.array([y for _, y in cuts])


def softmax(z):
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


# --- the model: embeddings of eight words, then three layers that each add something ---
V, s0 = len(vocab), 1 / np.sqrt(DIM)
E = [rng.normal(0, s0 if k == 0 else 0.6 * s0, (V, DIM)) for k in range(WINDOW)]
keys = [rng.normal(0, 1.4 * s0, (CELLS, DIM)) for _ in range(LAYERS)]
offsets = [np.zeros(CELLS) for _ in range(LAYERS)]
values = [rng.normal(0, 0.3 / np.sqrt(CELLS), (CELLS, DIM)) for _ in range(LAYERS)]
U = rng.normal(0, s0, (V, DIM))


def hidden_states(x, push=0.0, at=None):
    """Hidden states after every layer. push is added to the state number `at`; later layers see the result."""
    h, cells = [sum(E[k][x[:, k]] for k in range(WINDOW)) + (push if at == 0 else 0)], []
    for l in range(LAYERS):
        cells.append(np.maximum(h[-1] @ keys[l].T + offsets[l], 0))
        h.append(h[-1] + cells[-1] @ values[l] + (push if at == l + 1 else 0))
    return h, cells


x_train, y_train = examples(500)
params = [*E, *keys, *offsets, *values, U]
m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
for t in range(1, STEPS + 1):                                         # Adam
    batch = rng.integers(0, len(x_train), 32)
    x, y = x_train[batch], y_train[batch]
    h, cells = hidden_states(x)
    error = (softmax(h[-1] @ U.T) - np.eye(V)[y]) / len(y)
    d, g_keys, g_offsets, g_values = error @ U, [], [], []
    for l in reversed(range(LAYERS)):
        d_cells = (d @ values[l].T) * (cells[l] > 0)
        g_values.insert(0, cells[l].T @ d)
        g_keys.insert(0, d_cells.T @ h[l])
        g_offsets.insert(0, d_cells.sum(0))
        d = d + d_cells @ keys[l]
    g_E = [np.eye(V)[x[:, k]].T @ d for k in range(WINDOW)]
    for p, g, mi, vi in zip(params, [*g_E, *g_keys, *g_offsets, *g_values, error.T @ h[-1]], m, v):
        g = g + 1e-4 * p
        mi += 0.1 * (g - mi)
        vi += 0.001 * (g**2 - vi)
        p -= 0.01 * min(1, 2.05 - 2 * t / STEPS) * (mi / (1 - 0.9**t)) / (np.sqrt(vi / (1 - 0.999**t)) + 1e-8)

# --- the steering vector: mean of the positive texts minus mean of the negative texts ---
positive, negative = [], []
for _ in range(PAIRS):
    if MATCHED:
        noun, other, k = rng.choice(NOUNS), rng.choice(NOUNS), rng.integers(4)
        if rng.random() < 0.5:
            pair = [f"review : i {w} this place . the {noun} was" for w in ("loved", "hated")]
        else:
            pair = [f"review : the {other} was {w} and the {noun} was" for w in (POSITIVE[k], NEGATIVE[k])]
        texts = [p.split() for p in pair]
    else:
        texts = [r[:rng.integers(4, len(r))] for r in (review(True), review(False))]
    positive.append(context(texts[0]))
    negative.append(context(texts[1]))
h_positive, h_negative = (hidden_states(np.array(x))[0][LAYER] for x in (positive, negative))
vector = h_positive.mean(0) - h_negative.mean(0)

# --- measure: next word, and is the grammar still intact? -------------------------
start = np.array([context(f"review : {START.replace('soup', noun)}".split()) for noun in NOUNS])
x_test, _ = examples(40)
allowed = np.zeros((V, V))                                            # which word may follow which
np.add.at(allowed, (x_train[:, 0], y_train), 1)
allowed = allowed > 0


def measure(push):
    p = softmax(hidden_states(start, push, LAYER)[0][-1] @ U.T).mean(0)
    p_test = softmax(hidden_states(x_test, push, LAYER)[0][-1] @ U.T)
    return p[good_words].sum(), p[bad_words].sum(), (p_test * allowed[x_test[:, 0]]).sum(1).mean()


def write(push, length=12):
    words = f"review : {START}".split()
    for _ in range(length):
        p = softmax(hidden_states(np.array([context(words)]), push, LAYER)[0][-1] @ U.T)[0]
        words.append(vocab[rng.choice(V, p=p)])
        if words[-1] == "." and words[-2] in ("back", "return"):     # the review is finished
            break
    return " ".join(words[2:])


alphas = np.linspace(-4, 4, 33)
curves = np.array([measure(a * vector) for a in alphas])

# --- draw ----------------------------------------------------------------------
fig, (dose, states) = plt.subplots(1, 2, figsize=(11, 4.4), width_ratios=[1.4, 1], layout="constrained")
for curve, color, style, label in zip(curves.T, ["C2", "C7", "C0"], ["-", "-", "--"],
                                      ["a positive word", "a negative word", "grammar still intact"]):
    dose.plot(alphas, curve, style, color=color, label=label)
dose.axvline(STRENGTH, color="0.4", lw=1.2)
dose.set(title=f'what comes after "{START}"?', xlabel="strength of the push", ylabel="probability")
dose.legend(loc="center right", bbox_to_anchor=(1, 0.2))
middle, unit = (h_positive.mean(0) + h_negative.mean(0)) / 2, vector / np.linalg.norm(vector)
here = hidden_states(start)[0][LAYER]
groups = [(h_negative, "C7", "negative examples"), (h_positive, "C2", "positive examples"), (here, "0.5", "your text"),
          (here + STRENGTH * vector, "C3", "your text, steered")]
flat = np.vstack([g for g, _, _ in groups]) - middle
side = np.linalg.svd(flat - np.outer(flat @ unit, unit), full_matrices=False)[2][0]     # widest other direction
for group, color, label in groups:
    states.scatter((group - middle) @ unit, (group - middle) @ side, s=28, color=color, alpha=0.8, label=label)
states.set(title=f"hidden states at layer {LAYER}", xlabel="along the steering vector", ylabel="widest other direction")
states.legend(fontsize=8)

for a in (0, STRENGTH):
    good, bad, intact = measure(a * vector)
    print(f"strength {a}: positive {good:.0%}, negative {bad:.0%}, grammar intact {intact:.0%}")
    print("   " + "\n   ".join(write(a * vector) for _ in range(3)))
plt.show()
