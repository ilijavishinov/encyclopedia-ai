"""Dense retrieval & bi-encoders: what the wrong answers teach.

Trains a tiny bi-encoder (one vector per word, averaged) with a contrastive loss on
an invented language, and compares it with BM25 on the trained and on a new domain.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
HARD_NEGATIVES = False   # also show a passage on the same topic with another detail
BATCH = 16               # questions per training step, 2 to 32
TEMPERATURE = 0.1
REUSE = 0.4              # chance that a question reuses the passage's own word instead of the synonym
STEPS = 600
SEED = 7

TOPICS, DETAILS, DIM, FILLERS, TEST = 30, 8, 24, 40, 120
PER_TOPIC = 3 + DETAILS                  # ideas per topic: 3 for the topic itself, 1 per detail
IDEAS = 2 * TOPICS * PER_TOPIC           # topics 0-29 are the training domain, 30-59 the new one
rng = np.random.default_rng(SEED)

# passage = 3 topic words + 1 detail word + 3 fillers. Word 2i is the passages' word for idea i, 2i+1 its synonym.
topic, detail = np.repeat(np.arange(2 * TOPICS), DETAILS), np.tile(np.arange(DETAILS), 2 * TOPICS)
ideas = topic[:, None] * PER_TOPIC + np.c_[np.tile([0, 1, 2], (len(topic), 1)), 3 + detail]
passages = np.c_[2 * ideas, 2 * IDEAS + rng.integers(0, FILLERS, (len(topic), 3))]
HOME, AWAY = np.arange(TOPICS * DETAILS), np.arange(TOPICS * DETAILS, len(topic))


def ask(ids):
    """A question about each passage: 2 of its topic ideas, its detail, 2 fillers; mostly with synonyms."""
    keep = np.argsort(rng.random((len(ids), 3)), axis=1)[:, :2]
    chosen = np.c_[np.take_along_axis(ideas[ids], keep, 1), ideas[ids, 3]]
    return np.c_[2 * chosen + (rng.random(chosen.shape) >= REUSE), 2 * IDEAS + rng.integers(0, FILLERS, (len(ids), 2))]


def encode(words):
    """The encoder: average the word vectors and scale to length 1. Returns the length too, for the gradient."""
    v = table[words].mean(1)
    length = np.linalg.norm(v, axis=1, keepdims=True)
    return v / length, length


def bm25(questions, docs):
    has = (questions[:, :, None, None] == docs[None, None]).sum(-1)            # question, word, passage: count
    df = (has > 0).sum(-1, keepdims=True)
    idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
    return (idf * has * 2.2 / (has + 1.2)).sum(1)                              # all passages are equally long


def first_place(scores, gold, ids):
    """Share of questions whose best passage is the right one, and whose best passage has the right topic."""
    best = ids[scores.argmax(1)]
    return (best == gold).mean(), (topic[best] == topic[gold]).mean()


def train_step(ids):
    docs = ids
    if HARD_NEGATIVES:                   # same topic, other detail
        other = (detail[ids] + rng.integers(1, DETAILS, len(ids))) % DETAILS
        docs = np.r_[ids, topic[ids] * DETAILS + other]
    q_words, d_words = ask(ids), passages[docs]
    (q, q_len), (d, d_len) = encode(q_words), encode(d_words)
    logits = q @ d.T / TEMPERATURE
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    error = (p - np.eye(*p.shape)) / TEMPERATURE / len(ids)                    # d loss / d score
    grad = np.zeros_like(table)
    for words, u, length, g in [(q_words, q, q_len, error @ d), (d_words, d, d_len, error.T @ q)]:
        g = (g - (g * u).sum(1, keepdims=True) * u) / length / words.shape[1]  # through the normalisation
        np.add.at(grad, words, g[:, None])
    squares[:] += grad**2
    table[:] -= 0.05 * grad / (np.sqrt(squares) + 1e-8)                        # Adagrad


# --- train, testing as we go ---------------------------------------------
table = rng.normal(0, 0.3, (2 * IDEAS + FILLERS, DIM))
squares = np.zeros_like(table)
tests = {name: (gold := rng.choice(ids, TEST), ask(gold), ids) for name, ids in [("home", HOME), ("away", AWAY)]}
keyword = {name: first_place(bm25(q, passages[ids]), gold, ids)[0] for name, (gold, q, ids) in tests.items()}
history = []
for step in range(STEPS + 1):
    if step % 50 == 0:
        results = [first_place(encode(q)[0] @ encode(passages[ids])[0].T, gold, ids) for gold, q, ids in tests.values()]
        history.append([step, results[0][0], results[1][0], results[0][1]])
    train_step(rng.choice(HOME, BATCH, replace=False))
history = np.array(history)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), width_ratios=[1, 1.25], layout="constrained")
shown = np.array([t * DETAILS + a for t in (1, 8, 15, 22) for a in range(6)])
S = encode(ask(shown))[0] @ encode(passages[shown])[0].T
left.imshow(S, vmin=-0.1, vmax=1)
for b in range(4):
    left.add_patch(plt.Rectangle((6 * b - 0.5, 6 * b - 0.5), 6, 6, fill=False, ec="C1", lw=1.8))
best = S.argmax(1)
right_one = best == np.arange(24)
left.plot(best[right_one], np.flatnonzero(right_one), "o", color="C2", ms=5, label="best passage is right")
left.plot(best[~right_one], np.flatnonzero(~right_one), "x", color="C7", ms=6, mew=2, label="best passage is wrong")
left.set(title="similarity, 4 topics with 6 details each", xlabel="passages", ylabel="questions", xticks=[], yticks=[])
left.grid(False)
left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncols=2)
for column, color, name in [(1, "C0", "trained domain"), (2, "C1", "new domain"), (3, "C3", "trained domain: topic right")]:
    right.plot(history[:, 0], history[:, column], color=color, lw=2.5 if column < 3 else 1.5, label=name)
right.axhline(keyword["home"], color="C0", ls="--", lw=1.3, label="BM25, trained domain")
right.axhline(keyword["away"], color="C1", ls="--", lw=1.3, label="BM25, new domain")
right.set(xlabel="training step", ylabel="right passage ranked 1st", ylim=(0, 1.04), xlim=(0, STEPS))
right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3)

print(f"negatives        {'batch + hard' if HARD_NEGATIVES else 'batch only'}, batch of {BATCH}")
_, home, away, right_topic = history[-1]
print(f"trained domain   right passage first {home:.0%}, right topic first {right_topic:.0%}, BM25 {keyword['home']:.0%}")
print(f"new domain       right passage first {away:.0%}, BM25 {keyword['away']:.0%}")
plt.show()
