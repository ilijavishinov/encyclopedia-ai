"""Attention maps and their limits.

Trains a tiny attention network on restaurant reviews with "not", then compares the attention
weights with the effect of hiding each word. A penalty can teach the model to hide its reasons.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
REVIEW = "the food was not good today"
MIX_NEIGHBOURS = True    # False: attention reads the word vectors directly
PENALTY = 0.0            # lambda: cost of attending to opinion words and "not" (try 0.3)
SEED = 1                 # random start of the training
STEPS, BATCH, EMBED, HIDDEN = 300, 24, 6, 8

FILLERS = "the food was and service staff a place really we there today".split()
WORDS = ["…", "good", "great", "lovely", "tasty", "bad", "awful", "boring", "bland", "not", *FILLERS]
ID = {w: i for i, w in enumerate(WORDS)}    # 0 is the empty word, 1-4 positive, 5-8 negative, 9 "not"
LENGTH = 8


def make_reviews(n, rng):
    """One opinion word per review; "not" directly before it reverses the meaning, elsewhere it is a trap."""
    X, y = np.zeros((n, LENGTH), int), np.zeros(n)
    for i in range(n):
        size = rng.integers(5, 9)
        k, opinion, negated = rng.integers(1, size), rng.integers(8), rng.random() < 0.35
        X[i, :size] = rng.integers(10, len(WORDS), size)
        X[i, k] = 1 + opinion
        if negated:
            X[i, k - 1] = 9
        elif rng.random() < 0.5:
            X[i, rng.choice([j for j in range(size) if j not in (k, k - 1)])] = 9
        y[i] = (opinion < 4) != negated
    return X, y


def with_neighbours(E):
    """Put each vector next to that of its left and right neighbour: n, position, 3 * EMBED."""
    left, right = np.zeros_like(E), np.zeros_like(E)
    if MIX_NEIGHBOURS:
        left[:, 1:], right[:, :-1] = E[:, :-1], E[:, 1:]
    return np.concatenate([E, left, right], -1)


def forward(P, X, mask):
    inputs = with_neighbours(P["E"][X])
    H = np.tanh(inputs @ P["M"] + P["b"])                    # one vector per position, already mixed
    score = np.where(mask, H @ P["u"], -np.inf)
    weight = np.exp(score - score.max(1, keepdims=True))
    weight /= weight.sum(1, keepdims=True)
    summary = np.einsum("nt,nth->nh", weight, H)
    return inputs, H, weight, summary, 1 / (1 + np.exp(-(summary @ P["w"] + P["c"])))


def gradients(P, X, y):
    mask, key = X > 0, (X >= 1) & (X <= 9)
    inputs, H, weight, summary, p = forward(P, X, mask)
    n, error = len(y), (p - y) / len(y)
    value = H @ P["w"]
    on_key = (weight * key).sum(1, keepdims=True)
    d_score = weight * (error[:, None] * (value - (weight * value).sum(1, keepdims=True))     # cross-entropy
                        # - lambda log(1 - on_key)
                        + PENALTY / n / (1 - on_key + 1e-6) * (key - on_key))
    d_hidden = (weight * error[:, None])[..., None] * P["w"] + d_score[..., None] * P["u"]
    d_hidden *= (1 - H**2) * mask[..., None]
    d_input = d_hidden @ P["M"].T
    G = {"w": summary.T @ error, "c": error.sum(), "u": np.einsum("nt,nth->h", d_score, H),
         "b": d_hidden.sum((0, 1)),
         "M": np.einsum("nti,nth->ih", inputs, d_hidden), "E": np.zeros_like(P["E"])}
    own, left, right = np.split(d_input, 3, -1)
    np.add.at(G["E"], X, own)
    if MIX_NEIGHBOURS:
        np.add.at(G["E"], X[:, :-1], left[:, 1:])
        np.add.at(G["E"], X[:, 1:], right[:, :-1])
    G["E"][0] = 0                                            # the empty word stays a zero vector
    return G


def train(X, y, seed):
    rng = np.random.default_rng(seed)
    P = {"E": rng.normal(0, 0.5, (len(WORDS), EMBED)), "M": rng.normal(0, 0.4, (3 * EMBED, HIDDEN)),
         "b": np.zeros(HIDDEN),
         "u": rng.normal(0, 0.3, HIDDEN), "w": rng.normal(0, 0.5, HIDDEN), "c": np.zeros(())}
    P["E"][0] = 0
    m, v = ({k: np.zeros_like(p) for k, p in P.items()} for _ in range(2))
    for t in range(1, STEPS + 1):
        i = rng.integers(0, len(X), BATCH)
        for k, g in gradients(P, X[i], y[i]).items():        # Adam with a falling learning rate
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.99 * v[k] + 0.01 * g**2
            rate = 0.03 * (1 - 0.8 * t / STEPS)
            P[k] = P[k] - rate * m[k] / (1 - 0.9**t) / (np.sqrt(v[k] / (1 - 0.99**t)) + 1e-8)
    return P


def hide_each_word(P, X):
    """How far the probability moves when one position is replaced by the empty word."""
    mask = X > 0
    p, effect = forward(P, X, mask)[-1], np.zeros(X.shape)
    for t in range(X.shape[1]):
        shorter = X.copy()
        shorter[:, t] = 0
        effect[:, t] = abs(forward(P, shorter, mask)[-1] - p)
    return effect


# --- compute ------------------------------------------------------------
X, y = make_reviews(800, np.random.default_rng(100))
X_test, y_test = make_reviews(200, np.random.default_rng(101))
P, other = train(X, y, SEED), train(X, y, SEED + 1)
attention, p_test = forward(P, X_test, X_test > 0)[2], forward(P, X_test, X_test > 0)[-1]
effect = hide_each_word(P, X_test)
key = (X_test >= 1) & (X_test <= 9)

words = REVIEW.split()
review = np.array([[ID[w] for w in words]])
a_review, p_review = forward(P, review, review > 0)[2][0], forward(P, review, review > 0)[-1][0]
a_other = forward(other, review, review > 0)[2][0]

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), layout="constrained")
at = np.arange(len(words))
top.bar(at, a_review, 0.6, label="attention weight")
top.bar(at, a_other, 0.72, fill=False, edgecolor="k", label="attention after another random start")
top.bar(at, -hide_each_word(P, review)[0], 0.6, color="C1", label="effect of hiding the word (downwards)")
top.axhline(0, color="k", lw=0.8)
top.set_xticks(at, words, fontsize=12)
top.set(ylim=(-1.1, 1.5), title=f"p(positive) = {p_review:.2f}")
top.legend(ncols=2, loc="upper left")
real = X_test > 0
for group, color, name in [(real & ~key, "C0", "other words"), (key, "C1", 'opinion words and "not"')]:
    bottom.scatter(attention[group], effect[group], s=14, alpha=0.5, color=color, label=name)
bottom.set(xlabel="attention weight (all words of 200 new reviews)", ylabel="effect of hiding the word")
bottom.legend(loc="center")

print(f"words mixed: {MIX_NEIGHBOURS}, penalty: {PENALTY}")
print(f"accuracy on new reviews                {np.mean((p_test > 0.5) == y_test):.1%}")
print(f"attention on opinion words and 'not'   {(attention * key).sum(1).mean():.0%}")
print(f"share of the effect on these words     {(effect * key).sum() / effect.sum():.0%}")
print(f"top word is the same                   {np.mean(attention.argmax(1) == effect.argmax(1)):.0%}")
plt.show()
