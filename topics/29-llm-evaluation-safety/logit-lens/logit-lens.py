"""Logit lens & tuned lens: watching a model make up its mind.

Trains a very small residual language model, then decodes its hidden state after every layer into
words: directly (logit lens) and after a learned translation (tuned lens).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SENTENCE = "three days after Friday comes Monday ."   # or: the capital of France is Paris .
LENS_STEPS = 200          # training steps of the tuned lens (0 = logit lens)
ONLY_WEEKDAYS = False     # measure the distance only where the answer is a weekday
SEED = 5

DIM, CELLS, LAYERS, WINDOW, STEPS = 16, 24, 6, 5, 1100
FACTS = [f.split() for f in ["France Paris French", "Germany Berlin German", "Japan Tokyo Japanese",
                             "Egypt Cairo Arabic", "Brazil Brasilia Portuguese", "England London English"]]
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
NUMBERS = "one two three four five six".split()
sentences = [s for c, t, l in FACTS for s in (f"the capital of {c} is {t} .", f"people in {c} speak {l} .")] * 7
sentences += [f"{n} days after {d} comes {DAYS[(i + j + 1) % 7]} ."
              for i, d in enumerate(DAYS) for j, n in enumerate(NUMBERS)] * 3
vocab = sorted({w for s in sentences for w in s.split()})
index = {w: i for i, w in enumerate(vocab)}
rng = np.random.default_rng(SEED)


def windows(words):
    """Rows of the last five words (newest first), and the word that follows."""
    t, at = np.array([index[w] for w in words]), np.arange(WINDOW - 1, len(words) - 1)
    return np.stack([t[at - k] for k in range(WINDOW)], 1), t[at + 1]


def random_text(n):
    return windows(" ".join(rng.choice(sentences, n // 6)).split())


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def adam(params, gradients, steps, lr):
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        for p, g, mi, vi in zip(params, gradients(), m, v):
            mi += 0.1 * (g - mi)
            vi += 0.001 * (g**2 - vi)
            p -= lr * min(1, 2.05 - 2 * t / steps) * (mi / (1 - 0.9**t)) / (np.sqrt(vi / (1 - 0.999**t)) + 1e-8)


# --- the model: embeddings of five words, then six layers that each add something ---
V, s0 = len(vocab), 1 / np.sqrt(DIM)
E = [rng.normal(0, s0 if k == 0 else 0.7 * s0, (V, DIM)) for k in range(WINDOW)]
keys = [rng.normal(0, 1.4 * s0, (CELLS, DIM)) for _ in range(LAYERS)]
offsets = [np.zeros(CELLS) for _ in range(LAYERS)]
values = [rng.normal(0, 0.3 / np.sqrt(CELLS), (CELLS, DIM)) for _ in range(LAYERS)]
U = rng.normal(0, s0, (V, DIM))


def hidden_states(x):
    h, cells = [sum(E[k][x[:, k]] for k in range(WINDOW))], []
    for K, b, W in zip(keys, offsets, values):
        cells.append(np.maximum(h[-1] @ K.T + b, 0))
        h.append(h[-1] + cells[-1] @ W)
    return h, cells


x_train, y_train = random_text(3000)


def model_gradients():
    batch = rng.integers(0, len(x_train), 32)
    x, y = x_train[batch], y_train[batch]
    h, cells = hidden_states(x)
    error = (np.exp(log_softmax(h[-1] @ U.T)) - np.eye(V)[y]) / len(y)
    d, g_keys, g_offsets, g_values, g_E = error @ U, [], [], [], []
    for l in reversed(range(LAYERS)):
        d_cells = (d @ values[l].T) * (cells[l] > 0)
        g_values.insert(0, cells[l].T @ d)
        g_keys.insert(0, d_cells.T @ h[l])
        g_offsets.insert(0, d_cells.sum(0))
        d = d + d_cells @ keys[l]                  # the residual path passes the gradient on unchanged
    for k in range(WINDOW):
        g_E.append(np.eye(V)[x[:, k]].T @ d)
    return [*g_E, *g_keys, *g_offsets, *g_values, error.T @ h[-1]]


adam([*E, *keys, *offsets, *values, U], model_gradients, STEPS, 0.01)

# --- tuned lens: one affine translator per layer, trained towards the model's final prediction ---
h_train = hidden_states(x_train[:1500])[0]
final_train = np.exp(log_softmax(h_train[-1] @ U.T))
translators = []
for l in range(LAYERS):
    A, b = np.eye(DIM), np.zeros(DIM)              # "change nothing": the logit lens

    def lens_gradients():
        batch = rng.integers(0, len(final_train), 32)
        h = h_train[l][batch]
        d = (np.exp(log_softmax((h @ A.T + b) @ U.T)) - final_train[batch]) @ U / len(batch)
        return d.T @ h, d.sum(0)
    adam([A, b], lens_gradients, LENS_STEPS, 0.02)
    translators.append((A, b))
translators.append((np.eye(DIM), np.zeros(DIM)))


def read(h, tuned):
    """Log-probabilities of the next word, read at every layer."""
    return [log_softmax((hl @ A.T + b if tuned else hl) @ U.T) for hl, (A, b) in zip(h, translators)]


# --- measure on new text ---------------------------------------------------
x_new, y_new = random_text(3000)
weekday = x_new[:, 0] == index["comes"]
h_new = hidden_states(x_new)[0]
logp_final = read(h_new, False)[-1]
solved = np.mean(logp_final[weekday].argmax(1) == y_new[weekday])
use = weekday if ONLY_WEEKDAYS else np.full(len(x_new), True)
bits = {tuned: [np.mean(np.sum(np.exp(logp_final) * (logp_final - q), 1)[use]) / np.log(2) for q in read(h_new, tuned)]
        for tuned in (False, True)}

# --- draw -------------------------------------------------------------------
words = SENTENCE.split()
x_show = windows(["people", "in", "Egypt", "speak", "Arabic", "."] + words)[0][-(len(words) - 1):]
h_show = hidden_states(x_show)[0]
fig, ax = plt.subplot_mosaic([["logit", "tuned"], ["kl", "kl"]], figsize=(11, 7), height_ratios=[1.5, 1],
                             layout="constrained")
for key, tuned in [("logit", False), ("tuned", True)]:
    P = np.exp(np.array(read(h_show, tuned)))      # layer x position x word
    ax[key].imshow(P.max(2), origin="lower", cmap="Blues", vmin=0, vmax=1.2, aspect="auto")
    for (l, c), best in np.ndenumerate(P.argmax(2)):
        ax[key].text(c, l, vocab[best], ha="center", va="center", fontsize=8, color="w" if P[l, c, best] > 0.7 else "k",
                     weight="bold" if best == P[-1, c].argmax() else "normal")
    ax[key].set(title=f"{key} lens: next word, read at every layer", xlabel="last word read", ylabel="layer",
                xticks=range(len(words) - 1), xticklabels=words[:-1])
    ax[key].grid(False)
    ax["kl"].plot(bits[tuned], "o-", color="C0" if tuned else "C1", label=f"{key} lens")
ax["kl"].set(title="distance to the final prediction", xlabel="layer", ylabel="bits (KL)", ylim=(0, None))
ax["kl"].legend()

print(f"weekday sums solved by the model: {solved:.0%}")
print("layer            " + "".join(f"{l:>7}" for l in range(LAYERS + 1)))
for tuned in (False, True):
    print(f"{'tuned' if tuned else 'logit'} lens, bits " + "".join(f"{b:>7.2f}" for b in bits[tuned]))
at = x_show[:, 0].tolist().index(index["comes"] if "comes" in words else x_show[-2, 0])
for tuned in (False, True):
    guesses = [f"{vocab[q[at].argmax()]} {np.exp(q[at].max()):.0%}" for q in read(h_show, tuned)]
    print(f"after '{words[at]}', {'tuned' if tuned else 'logit'} lens: " + ", ".join(guesses))
plt.show()
