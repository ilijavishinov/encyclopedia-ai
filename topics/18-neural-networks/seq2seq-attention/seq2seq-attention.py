"""Seq2seq with attention: the decoder looks back at the input.

Trains two tiny RNN encoder-decoders on a toy "translation" of random letter
strings, one with attention and one that must pass everything through the last
encoder state, and shows where the first one looks while it writes.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TASK = "reverse"    # reverse, copy, sort
LENGTH = 8          # letters per string, 3 to 12
STEPS = 2500        # training steps
SEED = 1            # some random starts (try 2) settle on a diagonal shifted by two columns instead of one
LETTERS, HIDDEN, BATCH, LEARNING_RATE = "ABCDEFGH", 32, 24, 0.01
V, H = len(LETTERS), HIDDEN


def translate(x):
    return {"copy": x, "reverse": x[:, ::-1], "sort": np.sort(x, axis=1)}[TASK]


def new_model(rng):
    """Encoder Wx, Wh, b; decoder Uy, Us, bs; attention A; output Wo, bo.

    Row vectors everywhere: new state = tanh(input row + old state @ matrix + bias)."""
    s = 1 / np.sqrt(H)
    return {"Wx": rng.normal(0, 0.5, (V, H)), "Wh": rng.normal(0, s, (H, H)), "b": np.zeros(H),
            "Uy": rng.normal(0, 0.5, (V + 1, H)), "Us": rng.normal(0, s, (H, H)), "bs": np.zeros(H),
            "A": rng.normal(0, s, (H, H)),
            "Wo": rng.normal(0, s / np.sqrt(2), (2 * H, V)), "bo": np.zeros(V)}


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def forward(p, x, y=None, attention=True):
    """Read strings x, write the translation. y given: teacher forcing; y None: feed back own letters."""
    n, h = x.shape[1], np.zeros((len(x), H))
    hs = []
    for j in range(n):
        h = np.tanh(p["Wx"][x[:, j]] + h @ p["Wh"] + p["b"])
        hs.append(h)
    hs = np.stack(hs, 1)                                     # (strings, positions, H)
    keys = hs @ p["A"]
    s, previous, steps = h, np.full(len(x), V), []   # start from the last encoder state; V is the start token
    for i in range(n):
        s_new = np.tanh(p["Uy"][previous] + s @ p["Us"] + p["bs"])
        weights = softmax(np.einsum("bjh,bh->bj", keys, s_new)) if attention else np.zeros((len(x), n))
        context = np.einsum("bj,bjh->bh", weights, hs)       # weighted average of the encoder states
        probs = softmax(np.hstack([s_new, context]) @ p["Wo"] + p["bo"])
        steps.append((s, previous, s_new, weights, context, probs))
        s, previous = s_new, probs.argmax(1) if y is None else y[:, i]
    return hs, keys, steps


def gradients(p, x, y, attention):
    """Backpropagation through time, written out: output layer -> attention -> decoder -> encoder."""
    hs, keys, steps = forward(p, x, y, attention)
    g, dh, ds_next = {k: np.zeros_like(v) for k, v in p.items()}, np.zeros_like(hs), 0
    for i in reversed(range(x.shape[1])):
        s_old, previous, s, weights, context, probs = steps[i]
        d = (probs - np.eye(V)[y[:, i]]) / len(x)            # d loss / d logits for cross-entropy
        g["Wo"] += np.hstack([s, context]).T @ d
        g["bo"] += d.sum(0)
        back = d @ p["Wo"].T
        ds, dc = back[:, :H] + ds_next, back[:, H:]
        if attention:
            da = np.einsum("bh,bjh->bj", dc, hs)
            de = weights * (da - (weights * da).sum(1, keepdims=True))          # through the softmax
            dh += weights[..., None] * dc[:, None] + de[..., None] * (s @ p["A"].T)[:, None]
            ds = ds + np.einsum("bj,bjh->bh", de, keys)
            g["A"] += np.einsum("bj,bjh->bh", de, hs).T @ s
        dz = ds * (1 - s**2)
        np.add.at(g["Uy"], previous, dz)
        g["Us"] += s_old.T @ dz
        g["bs"] += dz.sum(0)
        ds_next = dz @ p["Us"].T
    dh[:, -1] += ds_next                                     # the decoder started from the last encoder state
    for j in reversed(range(x.shape[1])):
        dz = dh[:, j] * (1 - hs[:, j]**2)
        np.add.at(g["Wx"], x[:, j], dz)
        g["b"] += dz.sum(0)
        if j > 0:
            g["Wh"] += hs[:, j - 1].T @ dz
            dh[:, j - 1] += dz @ p["Wh"].T
    return g


def accuracy(p, attention):
    written = np.stack([s[5].argmax(1) for s in forward(p, x_test, None, attention)[2]], 1)
    return (written == y_test).mean(), (written == y_test).all(1).mean()


# --- train both models on the same strings ------------------------------
x_test = np.random.default_rng(808).integers(0, V, (100, LENGTH))
y_test = translate(x_test)
models, history = {}, {}
for attention in (True, False):
    p, rng = new_model(np.random.default_rng(SEED + 17)), np.random.default_rng(SEED)
    m, v = ({k: np.zeros_like(w) for k, w in p.items()} for _ in range(2))
    history[attention] = [(0, *accuracy(p, attention))]
    for step in range(1, STEPS + 1):
        x = rng.integers(0, V, (BATCH, LENGTH))
        g = gradients(p, x, translate(x), attention)
        clip = min(1, 1 / np.sqrt(sum((a**2).sum() for a in g.values())))
        for k in p:                                          # Adam
            m[k] += 0.1 * (clip * g[k] - m[k])
            v[k] += 0.001 * ((clip * g[k])**2 - v[k])
            p[k] -= LEARNING_RATE * m[k] / (1 - 0.9**step) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
        if step % 25 == 0:
            history[attention].append((step, *accuracy(p, attention)))
    models[attention] = p

steps = forward(models[True], x_test)[2]
alpha = np.stack([s[3] for s in steps], 1)                   # (strings, output position, input position)
written = np.stack([s[5].argmax(1) for s in steps], 1)
i, j = np.indices((LENGTH, LENGTH))
if TASK == "sort":                           # attention on inputs that hold the letter being written
    name, hit = "attention on inputs holding the letter", x_test[:, None, :] == y_test[:, :, None]
else:
    source = i if TASK == "copy" else LENGTH - 1 - i
    name, hit = "attention within ±1 of the matching input", abs(j - source) <= 1

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["curve", "curve"], [0, 1]], figsize=(9, 7.5), height_ratios=[1, 1.5],
                             layout="constrained")
for attention, color, label in [(True, "C0", "with attention"), (False, "C1", "without (final state only)")]:
    t, letters, strings = np.array(history[attention]).T
    ax["curve"].plot(t, letters, color=color, lw=2, label=f"{label}: letters")
    ax["curve"].plot(t, strings, "--", color=color, lw=1.3, label=f"{label}: whole strings")
ax["curve"].axhline(1 / V, color="0.6", ls=":", label="chance (one letter)")
ax["curve"].set(title=f"task: {TASK}, length {LENGTH}", xlabel="training step", ylabel="test accuracy",
                ylim=(0, 1.03))
ax["curve"].legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
for e in (0, 1):
    ax[e].imshow(np.sqrt(alpha[e]), vmin=0, vmax=1)          # square root: makes small weights visible
    ax[e].set_xticks(range(LENGTH), [LETTERS[c] for c in x_test[e]])
    ax[e].set_yticks(range(LENGTH), [LETTERS[c] for c in written[e]])
    ax[e].set(title=f"attention weights, test string {e + 1}", xlabel="input (read left to right)",
              ylabel="output")
    ax[e].grid(False)

print(f"task: {TASK}, length {LENGTH}, {STEPS} steps    letters   whole strings")
for attention, label in [(True, "with attention"), (False, "without attention")]:
    for t, letters, strings in [h for h in history[attention] if h[0] in (250, STEPS)]:
        print(f"{label:<18} step {t:<5}              {letters:6.1%}   {strings:6.1%}")
print(f"{name}: {(alpha * hit).sum(2).mean():.1%}")
plt.show()
