"""A sequential recommender with self-attention (SASRec in miniature).

Viewers follow series episode by episode, with random clips in between. One
causal attention layer, trained with hand-written backpropagation, learns to
look back to the last episode; a Markov chain sees only the last item.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
RANDOM_CLIPS = 0.4    # probability that the next item is a random clip
VISIBLE = 8           # how many of the last items the model may see (1 to 8)
POSITIONS = True      # use position embeddings
STEPS = 1000
SEED = 3
SERIES, EPISODES, CLIPS, LENGTH, D, BATCH = 5, 4, 6, 8, 16, 16
ITEMS = SERIES * EPISODES + CLIPS
NAMES = [f"{s}{e + 1}" for s in "ABCDE" for e in range(EPISODES)] + [f"c{i + 1}" for i in range(CLIPS)]

rng = np.random.default_rng(SEED)
clip_prob = 1 / np.arange(1, CLIPS + 1)
clip_prob /= clip_prob.sum()


def session(length):
    """One viewer: follows a series, starts another when it ends, random clips in between."""
    s, e, items = rng.integers(SERIES), rng.integers(EPISODES), []
    for _ in range(length):
        if rng.random() < RANDOM_CLIPS:
            items.append(SERIES * EPISODES + rng.choice(CLIPS, p=clip_prob))
        else:
            items.append(s * EPISODES + e)
            e += 1
            if e == EPISODES:
                s, e = (s + rng.integers(1, SERIES)) % SERIES, 0
    return items


def true_next(history):
    """Exact probabilities of the next item, given what is visible in the history."""
    p = np.zeros(ITEMS)
    p[-CLIPS:] = RANDOM_CLIPS * clip_prob
    episodes = [i for i in history if i < SERIES * EPISODES]
    if not episodes:
        p[:-CLIPS] = (1 - RANDOM_CLIPS) / (SERIES * EPISODES)
    elif episodes[-1] % EPISODES < EPISODES - 1:
        p[episodes[-1] + 1] = 1 - RANDOM_CLIPS
    else:                                  # the series is over: any other series may start
        starts = [s * EPISODES for s in range(SERIES) if s != episodes[-1] // EPISODES]
        p[starts] = (1 - RANDOM_CLIPS) / len(starts)
    return p


def softmax(z):
    z = np.exp(z - z.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


i, j = np.indices((LENGTH, LENGTH))
allowed = (j <= i) & (j > i - VISIBLE)     # no peeking ahead, and at most VISIBLE items back


def forward(p, X):
    x = p["items"][X] + (p["positions"] if POSITIONS else 0)
    q, k, v = x @ p["Q"], x @ p["K"], x @ p["V"]
    attention = softmax(np.where(allowed, q @ k.transpose(0, 2, 1) / np.sqrt(D), -1e9))
    h = x + attention @ v                  # residual connection
    return h @ p["items"].T + p["bias"], (x, q, k, v, attention, h)


def gradients(p, X, Y):
    """Every position predicts its next item; cross-entropy over all items."""
    logits, (x, q, k, v, a, h) = forward(p, X)
    err = (softmax(logits) - np.eye(ITEMS)[Y]) / Y.size
    dh = err @ p["items"]
    da = dh @ v.transpose(0, 2, 1)
    dz = a * (da - (a * da).sum(-1, keepdims=True)) / np.sqrt(D)
    dq, dk, dv = dz @ k, dz.transpose(0, 2, 1) @ q, a.transpose(0, 2, 1) @ dh
    dx = dh + dq @ p["Q"].T + dk @ p["K"].T + dv @ p["V"].T
    outer = lambda left, right: np.einsum("bti,btj->ij", left, right)
    g = {"items": outer(err, h), "positions": dx.sum(0), "bias": err.sum((0, 1)),
         "Q": outer(x, dq), "K": outer(x, dk), "V": outer(x, dv)}
    np.add.at(g["items"], X, dx)           # the item table is used at the input and at the output
    return g


# --- data and simple baselines -------------------------------------------
train = np.array([session(LENGTH + 1) for _ in range(2000)])
test = np.array([session(LENGTH) for _ in range(400)])
answer = np.array([true_next(h) for h in test])
hit_rate = lambda score: answer[np.arange(len(test)), score.argmax(1)].mean()

popular = np.bincount(train.ravel(), minlength=ITEMS) / train.size
follows, together = np.tile(popular, (ITEMS, 1)), np.tile(popular, (ITEMS, 1))
np.add.at(follows, (train[:, :-1], train[:, 1:]), 1)
for a in range(LENGTH):
    for b in range(a + 1, LENGTH + 1):
        np.add.at(together, (train[:, a], train[:, b]), 1)
markov = follows / follows.sum(1, keepdims=True)
together /= together.sum(1, keepdims=True)
no_order = together[test].sum(1)           # every past item votes, whatever its place
np.put_along_axis(no_order, test, 0, 1)    # never suggest what was already seen
baselines = {"Markov chain": hit_rate(markov[test[:, -1]]), "order ignored": hit_rate(no_order),
             "most popular": hit_rate(np.tile(popular, (len(test), 1)))}

# --- train with Adam ----------------------------------------------------
p = {"items": rng.normal(0, 0.3, (ITEMS, D)), "positions": rng.normal(0, 0.1, (LENGTH, D)),
     "Q": rng.normal(0, 0.3, (D, D)), "K": rng.normal(0, 0.3, (D, D)), "V": rng.normal(0, 0.1, (D, D)),
     "bias": np.zeros(ITEMS)}
m, s = [{name: np.zeros_like(value) for name, value in p.items()} for _ in range(2)]
history = []
for step in range(STEPS + 1):
    if step % 50 == 0:
        history.append((step, hit_rate(forward(p, test)[0][:, -1])))
    batch = train[rng.integers(0, len(train), BATCH)]
    rate = 0.02 * max(0.05, 1 - step / STEPS)
    for name, g in gradients(p, batch[:, :-1], batch[:, 1:]).items():
        m[name] += 0.1 * (g - m[name])
        s[name] += 0.001 * (g**2 - s[name])
        mean, square = m[name] / (1 - 0.9**(step + 1)), s[name] / (1 - 0.999**(step + 1))
        p[name] -= rate * mean / (np.sqrt(square) + 1e-8)

logits, (*_, attention, _) = forward(p, test)
is_episode = test < SERIES * EPISODES
last_episode = np.where(is_episode, np.arange(LENGTH), -1).max(1)      # -1: only random clips
with_episode = last_episode >= 0
focus = (attention[:, -1].argmax(1) == last_episode)[with_episode].mean()
# draw a viewer who has just seen two random clips in the middle of a series
user = int(np.argmax((last_episode == LENGTH - 3) & (test[:, -3] % EPISODES < EPISODES - 1)))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["attention", "train"], ["next", "next"]], figsize=(9.5, 7.5),
                             layout="constrained")
ax["attention"].imshow(attention[user], vmin=0, vmax=1)
ax["attention"].set_xticks(range(LENGTH), [NAMES[i] for i in test[user]])
ax["attention"].set_yticks(range(LENGTH), [NAMES[i] for i in test[user]])
ax["attention"].set(title="attention for one viewer", xlabel="looks back at", ylabel="after watching")
ax["attention"].grid(False)
ax["train"].plot(*np.array(history).T, lw=2.4, label="attention model")
ax["train"].axhline(answer.max(1).mean(), color="0.5", ls="--", label="best possible")
for (name, value), color in zip(baselines.items(), ["C2", "C4", "C1"]):
    ax["train"].axhline(value, color=color, label=name)
ax["train"].set(title="hit rate@1 on new viewers", xlabel="training step", ylim=(0, None))
ax["train"].legend()
x = np.arange(ITEMS)
ax["next"].bar(x - 0.2, softmax(logits[user, -1]), 0.4, label="attention model")
ax["next"].bar(x + 0.2, markov[test[user, -1]], 0.4, color="0.7", label="Markov chain")
ax["next"].hlines(answer[user], x - 0.45, x + 0.45, color="C7", lw=2, label="true probability")
ax["next"].set_xticks(x, NAMES)
ax["next"].set(title="next item after " + " ".join(NAMES[i] for i in test[user]), ylabel="probability")
ax["next"].legend()

print(f"hit rate@1, attention model   {history[-1][1]:.1%}")
for name, value in baselines.items():
    print(f"  {name:<28}{value:.1%}")
print(f"  {'best possible':<28}{answer.max(1).mean():.1%}")
print(f"strongest attention is on the last episode in {focus:.0%} of the histories")
plt.show()
