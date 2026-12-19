"""Induction heads: how a transformer copies a pattern.

A model with only four numbers: a previous-token head, an induction head that searches its notes,
a copy weight and the weight of letter-pair statistics. Gradient descent switches the circuit on.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TEXT = "ZORVAXMETZORVA"
REPEATING = 0.5        # share of the training texts whose second half repeats the first (0 to 1)
SWITCH_OFF = "none"    # none, first (previous-token head), second (induction head)
STEPS = 1600
SEED = 1

LENGTH, HALF, BATCH = 24, 12, 8
ENGLISH = ("the quick answer to a hard question is often not the best one because we like to think that the "
           "world is simple and people who have looked at many examples know that most things depend on each "
           "other in ways that nobody expects when they begin to work with numbers just give me very good food "
           "every day for the next few years")
rng = np.random.default_rng(SEED)
I = np.eye(26)


def to_numbers(s):
    return np.array([ord(c) - 65 for c in s.upper() if c.isalpha()])


# letter-pair statistics: P[a, b] = how often b follows a
letters = to_numbers(ENGLISH)
P = np.full((26, 26), 0.6)
np.add.at(P, (letters[:-1], letters[1:]), 1)
P /= P.sum(1, keepdims=True)


def random_texts(n, share):
    x = np.zeros((n, LENGTH), int)
    x[:, 0] = rng.integers(0, 26, n)
    for t in range(1, LENGTH):
        x[:, t] = (P[x[:, t - 1]].cumsum(1) > rng.random((n, 1))).argmax(1)
    repeat = rng.random(n) < share
    x[repeat, HALF:] = x[repeat, :HALF]
    return x


def softmax(z):
    z = np.exp(z - z.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


def forward(params, x):
    """x: texts x letters. Returns both attention maps and the probabilities of every next letter."""
    a, b, c, g = params
    n = x.shape[1]
    future = np.where(np.tril(np.ones((n, n))) == 1, 0, -np.inf)     # nobody may look ahead
    attention1 = softmax(a * np.eye(n, k=-1) + future)               # looks one step back
    notes = attention1 @ I[x]                                        # "the letter before me was ..."
    attention2 = softmax(b * (I[x] @ notes.transpose(0, 2, 1)) + future)   # where does a note say my letter?
    scores = g * np.log(P)[x] + c * (attention2 @ I[x])              # pair statistics + copy
    return attention1, attention2, softmax(scores)


def losses(params, x):
    """Surprise at every letter from the second on."""
    p = forward(params, x)[2][:, :-1]
    return -np.log(np.take_along_axis(p, x[:, 1:, None], 2)[..., 0])


# --- train: with four parameters, a numerical gradient is enough -------------
pool, test = random_texts(600, REPEATING), random_texts(60, 1)
params, rate = np.array([0.1, 0.1, 0.1, 0.0]), np.array([1, 1, 1, 0.4])
history = []
for step in range(STEPS + 1):
    if step % 20 == 0:
        test_loss = losses(params, test).mean(0)
        history.append([step, test_loss[:HALF - 1].mean(), test_loss[HALF:].mean(), *params])
    batch = pool[rng.integers(0, len(pool), BATCH)]
    nudges = 1e-3 * np.eye(4)
    params = params - rate * [(losses(params + d, batch).mean() - losses(params - d, batch).mean()) / 2e-3 for d in nudges]
history = np.array(history)

# --- use it on your text -------------------------------------------------------
used = params * [SWITCH_OFF != "first", 1, SWITCH_OFF != "second", 1]
x = to_numbers(TEXT)[None]
attention1, attention2, guess = forward(used, x)
pairs_only = softmax(params[3] * np.log(P)[x])[0, -1]

# --- draw -----------------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["loss", "numbers"], ["first", "second"]], figsize=(9.5, 8), height_ratios=[1, 1.6],
                             layout="constrained")
ax["loss"].plot(history[:, 0], history[:, 1], color="0.4", label="first half (nothing to copy)")
ax["loss"].plot(history[:, 0], history[:, 2], color="C2", lw=2, label="second half (repeats the first)")
ax["loss"].set(title="the repeated half suddenly becomes easy", xlabel="training step", ylabel="loss per letter",
               ylim=(0, None))
ax["loss"].legend()
for k, name in enumerate(["a: write notes", "b: search notes", "c: copy", "g: pair statistics"]):
    ax["numbers"].plot(history[:, 0], history[:, 3 + k], label=name)
ax["numbers"].set(title="the four numbers grow together", xlabel="training step")
ax["numbers"].legend()
for key, A, cmap, title in [("first", attention1, "Blues", "layer 1: previous-token head"),
                            ("second", attention2[0], "Oranges", "layer 2: induction head")]:
    ax[key].imshow(A, cmap=cmap, vmin=0, vmax=1)
    ax[key].set(title=title, xlabel="looks at", ylabel="from letter", xticks=range(x.size), yticks=range(x.size),
                xticklabels=list(TEXT), yticklabels=list(TEXT))
    ax[key].grid(False)

drop = history[np.argmax(history[:, 2] < 2.2), 0] if (history[:, 2] < 2.2).any() else None
print(f"a, b, c, g after training: {np.round(params, 2)}")
print(f"loss per letter: first half {history[-1, 1]:.2f}, second half {history[-1, 2]:.2f}")
print(f"loss of the second half falls below 2.2 at step {drop:.0f}" if drop is not None else "no jump so far")
best = guess[0, -1].argsort()[::-1][:3]
print(f"next letter after {TEXT}: " + ", ".join(f"{chr(65 + v)} {guess[0, -1, v]:.0%}" for v in best))
print(f"pair statistics only: {chr(65 + pairs_only.argmax())} {pairs_only.max():.0%}")
plt.show()
