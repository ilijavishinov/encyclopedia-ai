"""Conditional random fields: labelling sequences as a whole.

Trains a linear-chain CRF on toy sentences with person and place names and
compares it with a classifier that labels every word on its own.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SENTENCE = "Ada Jordan visited Lima"      # words outside the lists below count as unknown names
TRANSITION_SCALE = 1.0                    # 0 switches the learned transition scores off
UNKNOWN = 0.2                             # share of unknown names in the data
TRAIN_SENTENCES = 100
EPOCHS = 100
SEED = 1

TAGS = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC"]    # begin / inside of a person or a place, or outside
O, BP, IP, BL, IL = range(5)
WORDS = {
    "lowercase": "visited met left welcomed and the mayor spoke in from near of".split(),
    "first name": "Ada Grace Omar Maria Alan".split(), "surname": "Turing Hopper Khan Rossi Curie".split(),
    "city": "Lima Oslo Cairo Paris".split(), "place 1": "New San Cape".split(), "place 2": "York Marino Town".split(),
    "ambiguous": "Jordan Washington Florence".split(), "unknown": "Qimra Veltin Zorblax Dorvu".split(),
}
CLASS = {word: i for i, words in enumerate(WORDS.values()) for word in words}


def features(words):
    """One row per word: bias, the class of the word, and "comes after in/from/near/of"."""
    F = np.zeros((len(words), len(WORDS) + 2))
    F[:, 0] = 1
    for t, word in enumerate(words):
        F[t, 1 + CLASS.get(word, len(WORDS) - 1)] = 1
        F[t, -1] = t > 0 and words[t - 1] in ("in", "from", "near", "of")
    return F


def make_sentence(rng):
    words, tags = [], []

    def name(kind, tag):                          # names may be ambiguous or unknown
        u = rng.random()
        if u < UNKNOWN:
            kind = "unknown"
        elif u < UNKNOWN + 0.2 and kind in ("first name", "surname", "city"):
            kind = "ambiguous"
        words.append(rng.choice(WORDS[kind]))
        tags.append(tag)

    def person():
        u = rng.random()
        name("first name", BP)
        if u < 0.15:
            name("first name", IP)
        if u < 0.75:
            name("surname", IP)

    def place():
        if rng.random() < 0.6:
            name("city", BL)
        else:
            name("place 1", BL)
            name("place 2", IL)

    pattern = rng.choice(["P visited L", "P from L met P", "the mayor of L met P", "L welcomed P",
                          "P and P left L", "in L P spoke"])
    for piece in pattern.split():
        if piece in "PL":
            person() if piece == "P" else place()
        else:
            words.append(piece)
            tags.append(O)
    return features(words), np.array(tags)


def logsumexp(x, axis=0):
    """Add numbers that are stored as logarithms, without overflow."""
    top = x.max(axis, keepdims=True)
    return np.log(np.exp(x - top).sum(axis)) + top.squeeze(axis)


def forward_backward(S, T):
    """S[t, j]: score of tag j at word t. T[i, j]: score of tag j after tag i (last row: start)."""
    n, k = S.shape
    A, B = np.zeros((n, k)), np.zeros((n, k))
    A[0] = S[0] + T[k]
    for t in range(1, n):
        A[t] = S[t] + logsumexp(A[t - 1][:, None] + T[:k])
    for t in range(n - 2, -1, -1):
        B[t] = logsumexp(T[:k] + S[t + 1] + B[t + 1], axis=1)
    log_z = logsumexp(A[-1])
    pairs = np.exp(A[:-1, :, None] + T[:k] + (S[1:] + B[1:])[:, None, :] - log_z)
    return log_z, np.exp(A + B - log_z), pairs    # Z, tag probabilities, transition probabilities


def viterbi(S, T):
    best, back = S[0] + T[-1], []
    for s in S[1:]:
        score = best[:, None] + T[:-1]
        back.append(score.argmax(0))
        best = score.max(0) + s
    path = [best.argmax()]
    for b in reversed(back):
        path.append(b[path[-1]])
    return np.array(path[::-1])


def entities(tags):
    """Set of (start, end, type), so that only exact matches count."""
    found, start = set(), None
    for t, tag in enumerate([*tags, O]):
        if start is not None and tag != tags[start] + 1:
            found.add((start, t, tags[start]))
            start = None
        if tag in (BP, BL):
            start = t
    return found


def f1(data, W, T):
    pairs = [(entities(viterbi(F @ W, T)), entities(y)) for F, y in data]
    return 2 * sum(len(a & b) for a, b in pairs) / max(1, sum(len(a) + len(b) for a, b in pairs))


def train(data, test, use_transitions):
    """Gradient = observed counts minus expected counts, followed with Adam."""
    W, T = np.zeros((data[0][0].shape[1], 5)), np.zeros((6, 5))
    m, v, history = [0, 0], [0, 0], [f1(test, W, T)]
    words = sum(len(y) for _, y in data)
    for epoch in range(1, EPOCHS + 1):
        gW, gT = -5e-4 * W * words, -5e-4 * T * words       # weight decay
        for F, y in data:
            _, p, pairs = forward_backward(F @ W, T)
            gW += F.T @ (np.eye(5)[y] - p)
            np.add.at(gT, (np.r_[5, y[:-1]], y), 1)
            gT[5] -= p[0]
            gT[:5] -= pairs.sum(0)
        for i, (param, g) in enumerate([(W, gW / words), (T, gT / words * use_transitions)]):
            m[i], v[i] = 0.9 * m[i] + 0.1 * g, 0.999 * v[i] + 0.001 * g**2
            param += 0.1 * m[i] / (1 - 0.9**epoch) / (np.sqrt(v[i] / (1 - 0.999**epoch)) + 1e-8)
        if epoch % 4 == 0:
            history.append(f1(test, W, T))
    return W, T, history


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
data = [make_sentence(rng) for _ in range(TRAIN_SENTENCES)]
test = [make_sentence(rng) for _ in range(200)]
W, T, history = train(data, test, True)
W0, T0, history0 = train(data, test, False)
words = SENTENCE.split()
S = features(words) @ W
_, prob, pairs = forward_backward(S, T * TRANSITION_SCALE)
path = viterbi(S, T * TRANSITION_SCALE)
alone = (features(words) @ W0).argmax(1)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["lattice", "lattice"], ["table", "curve"]], figsize=(9.5, 8), layout="constrained")
a, x = ax["lattice"], np.arange(len(words))
for t, i, j in np.argwhere(pairs > 0.01):
    a.plot([t, t + 1], [i, j], color="C0", alpha=0.35, lw=8 * pairs[t, i, j], zorder=1)
a.scatter(*np.meshgrid(x, range(5)), s=20 + 900 * prob.T, color="C0", alpha=0.8, zorder=2)
a.plot(x, path, "k", zorder=3, label="CRF: best sequence")
a.plot(x + 0.13, alone - 0.25, "x", color="C1", ms=9, mew=2.5, label="word by word", zorder=4)
for t, j in np.argwhere(prob > 0.1):
    a.text(t, j, f"{prob[t, j]:.0%}", ha="center", va="center", fontsize=8, color="w", zorder=5)
a.set(title="label probabilities (circles) and transitions (lines)", xticks=x, yticks=range(5), yticklabels=TAGS,
      ylim=(5.2, -0.6))
a.set_xticklabels(words, fontsize=11, fontweight="bold")
a.legend(loc="lower left", ncols=2)

limit = abs(T).max()
ax["table"].imshow(T, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
for (i, j), value in np.ndenumerate(T):
    ax["table"].text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=8.5,
                     color="w" if abs(value) > 0.6 * limit else "k")
ax["table"].set(title="learned transition scores", xticks=range(5), xticklabels=TAGS, yticks=range(6),
                yticklabels=[*TAGS, "start"], xlabel="next label", ylabel="previous label")
ax["table"].grid(False)
ax["curve"].plot(np.arange(len(history)) * 4, history, label="CRF")
ax["curve"].plot(np.arange(len(history0)) * 4, history0, label="word by word")
ax["curve"].set(title="entities found exactly (test F1)", xlabel="training epoch", ylabel="F1", ylim=(0, 1))
ax["curve"].legend(loc="lower right")

print(f"entity F1        CRF {history[-1]:.1%}, word by word {history0[-1]:.1%}")
print(f"{'word':<12}{'CRF':<8}{'alone':<8}" + "".join(f"{t:>7}" for t in TAGS))
for t, word in enumerate(words):
    print(f"{word:<12}{TAGS[path[t]]:<8}{TAGS[alone[t]]:<8}" + "".join(f"{p:>7.0%}" for p in prob[t]))
plt.show()
