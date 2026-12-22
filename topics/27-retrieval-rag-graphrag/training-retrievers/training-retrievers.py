"""Training retrievers: in-batch negatives, hard negatives and false negatives.

A toy dual encoder (two linear maps + cosine similarity) is trained with the InfoNCE loss on simulated
query and document features. Easy in-batch negatives teach the topic; hard negatives (same topic, other
item) teach the details; mislabelled "negatives" that are really relevant teach the wrong thing.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BATCH = 16          # queries per batch: 4, 8, 16, 32 or 64
HARD = 1            # mined hard negatives per query: 0, 1, 2 or 3
FALSE_NEG = 0.0     # share of mined hard negatives that are really relevant (0 ... 0.5)
STEPS = 400
SEED = 1

T, M, D, K = 40, 25, 24, 16     # topics, items per topic, raw feature dims, embedding dims
TAU, LR, EVERY = 0.05, 0.003, 20   # softmax temperature (fixed on the page), Adam step, test every 20 steps


def unit(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / n, n


rng = np.random.default_rng(SEED)
z = np.hstack([np.repeat(rng.normal(0, 3, (T, 4)), M, 0),     # topic: strong, easy to see
               rng.normal(0, 1, (T * M, 8))])                 # item details: weaker
Pq, Pd = rng.normal(size=(12, D)), rng.normal(size=(12, D))
Pd[:4] = Pq[:4]                                                 # topic words look alike in both
docs = np.vstack([z @ Pd + rng.normal(0, 1, (T * M, D)) for _ in range(2)])   # 2 documents per item
item_of_doc = np.tile(np.arange(T * M), 2)
test = np.arange(T * M).reshape(T, M)[:, :3].ravel()          # 120 held-out items, 3 per topic
train = np.setdiff1d(np.arange(T * M), test)
query = lambda items, r: z[items] @ Pq + r.normal(0, 2, (len(items), D))   # questions are noisier
test_item = np.repeat(test, 4)
test_q = query(test_item, np.random.default_rng(99))


def recall_at_1(Eq, Ed):
    top = (unit(test_q @ Eq)[0] @ unit(docs @ Ed)[0].T).argmax(1)
    return np.mean(item_of_doc[top] == test_item)


def make_batch(r, batch, hard, false_neg):
    items = r.choice(train, batch, replace=False)
    pos = items + T * M * r.integers(0, 2, batch)              # one of the item's two documents
    cand, kind = [pos], [np.zeros(batch, int)]
    for _ in range(hard):                                       # mined: same topic, another item
        other = (items // M) * M + (items % M + 1 + r.integers(0, M - 1, batch)) % M
        fake = r.random(batch) < false_neg                      # ... or by mistake the twin document
        cand.append(np.where(fake, (pos + T * M) % (2 * T * M), other + T * M * r.integers(0, 2, batch)))
        kind.append(np.where(fake, 2, 1))
    return items, np.concatenate(cand), np.concatenate(kind)


def train_run(batch, hard, false_neg, tau, seed):
    r = np.random.default_rng(seed)
    Eq, Ed = r.normal(0, 0.01, (D, K)), r.normal(0, 0.01, (D, K))
    m1, m2 = [np.zeros((D, K))] * 2, [np.zeros((D, K))] * 2
    hist = [(0, recall_at_1(Eq, Ed))]
    for step in range(1, STEPS + 1):
        items, cand, _ = make_batch(r, batch, hard, false_neg)
        Xq, Xd = query(items, r), docs[cand]
        (uq, nq), (ud, nd) = unit(Xq @ Eq), unit(Xd @ Ed)
        S = uq @ ud.T / tau                                     # column i is query i's positive
        P = np.exp(S - S.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        G = P.copy()
        G[np.arange(batch), np.arange(batch)] -= 1              # dLoss/dS = softmax - one-hot
        G /= batch * tau
        gq, gd = G @ ud, G.T @ uq
        gq = (gq - (gq * uq).sum(1, keepdims=True) * uq) / nq   # back through the normalisation
        gd = (gd - (gd * ud).sum(1, keepdims=True) * ud) / nd
        grads = [Xq.T @ gq, Xd.T @ gd]
        for i, W in enumerate([Eq, Ed]):                        # Adam
            m1[i] = 0.9 * m1[i] + 0.1 * grads[i]
            m2[i] = 0.999 * m2[i] + 0.001 * grads[i] ** 2
            W -= LR * (m1[i] / (1 - 0.9 ** step)) / (np.sqrt(m2[i] / (1 - 0.999 ** step)) + 1e-8)
        if step % EVERY == 0:
            hist.append((step, recall_at_1(Eq, Ed)))
    return np.array(hist), Eq, Ed


h, Eq, Ed = train_run(BATCH, HARD, FALSE_NEG, TAU, SEED)
base, _, _ = train_run(16, 0, 0.0, TAU, SEED)

# one batch of 8 questions through the trained model: who gets the probability?
items, cand, kind = make_batch(np.random.default_rng(7), 8, HARD, FALSE_NEG)
S = unit(query(items, np.random.default_rng(8)) @ Eq)[0] @ unit(docs[cand] @ Ed)[0].T / TAU
P = np.exp(S - S.max(1, keepdims=True))
P /= P.sum(1, keepdims=True)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=[1.1, 1], layout="constrained")
ax[0].plot(h[:, 0], h[:, 1], "o-", ms=3, color="C0",
           label=f"batch {BATCH}, {HARD} hard neg., {FALSE_NEG:.0%} false")
ax[0].plot(base[:, 0], base[:, 1], "--", color="0.6", label="batch 16, in-batch negatives only")
ax[0].set(xlabel="training step", ylabel="recall@1 on held-out questions", ylim=(0, 1))
ax[0].legend(loc="lower right")
ax[1].imshow(P, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax[1].grid(False)
for j, k in enumerate(kind):
    for i in range(8):
        if k == 0 and j == i:
            ax[1].add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="C1", lw=2))
        if k > 0 and j % 8 == i:
            ax[1].text(j, i, "x" if k == 2 else "h", ha="center", va="center",
                       color="C1" if k == 2 else "0.4")
ax[1].set(xlabel="documents in the batch (positives, then hard negatives)", ylabel="question",
          title="softmax per question (box: positive, h: hard neg., x: false neg.)")

print(f"recall@1 after {STEPS} steps   {h[-3:, 1].mean():.3f} (mean of the last 3 checks)")
print(f"recall@1 at step 80        {h[4, 1]:.3f}")
print(f"baseline (16, no hard)     {base[-3:, 1].mean():.3f}, at step 80: {base[4, 1]:.3f}")
print(f"positive's softmax share   {np.mean(np.diag(P)):.3f} in the example batch")
plt.show()
