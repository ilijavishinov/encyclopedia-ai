"""Retrieval-augmented language models: a kNN-LM on a toy world.

A "network" knows frequent topics well, rare ones partly and a new domain not at all. A datastore of
(context vector, next word) pairs is searched for the nearest contexts, and their vote is mixed in.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DOMAIN = "in"       # test text: "in" (training domain), "out" (new domain, not stored), "add" (new domain, stored)
STORE_SIZE = 2048   # stored contexts from the training domain (the page offers 256 ... 8192)
K = 16              # neighbours
LAM = 0.5           # mixing weight of the neighbours
SEED = 5

WORDS = ["the", "Paris", "1889", "river", "Curie", "blue"]
V, TOP, SPREAD, TAU, EPS = len(WORDS), 0.8, 0.1, 0.02, 0.01
rng = np.random.default_rng(SEED)


def place(n, x0, x1, centres, min_gap=0.38):
    out = []
    for _ in range(5000):
        m = np.array([rng.uniform(x0, x1), rng.uniform(-0.9, 0.9)])
        if all(np.hypot(*(m - c)) > min_gap for c in centres + out):
            out.append(m)
            if len(out) == n:
                break
    return out


known = place(16, -0.95, 0.3, [])                 # topics of the training domain
new = place(5, 0.55, 0.95, known)                 # topics of a new domain
mu_in, mu_new = np.array(known), np.array(new)
tok_in, tok_new = rng.integers(V, size=len(known)), rng.integers(V, size=len(new))
freq = 1 / np.arange(1, len(known) + 1) ** 1.1    # Zipf-like topic frequencies
freq /= freq.sum()
learnt = freq * 3000 / (freq * 3000 + 60)         # how well the network knows each topic


def truth(tok):                                   # next-word distribution of a topic
    p = np.full((len(tok), V), (1 - TOP) / (V - 1))
    p[np.arange(len(tok)), tok] = TOP
    return p


T_in, T_new = truth(tok_in), truth(tok_new)
unigram = freq @ T_in


def p_lm(x):
    """Soft topic membership; far from every known topic the network falls back to word frequencies."""
    g = np.exp(-((x[:, None, :] - mu_in[None]) ** 2).sum(-1) / (2 * 0.15**2))
    gb = np.exp(-0.3**2 / (2 * 0.15**2))
    z = g.sum(1, keepdims=True) + gb
    per_topic = learnt[:, None] * T_in + (1 - learnt[:, None]) * unigram
    return (g / z) @ per_topic + (gb / z) * unigram


def sample(mu, T, n, p_topic):
    c = rng.choice(len(mu), size=n, p=p_topic)
    x = mu[c] + rng.normal(0, SPREAD, (n, 2))
    y = np.array([rng.choice(V, p=T[i]) for i in c])
    return x, y


def p_knn(x, keys, vals, k):
    """Each of the k nearest stored contexts votes for its next word, weighted by exp(-distance^2 / tau)."""
    d2 = ((x[:, None, :] - keys[None]) ** 2).sum(-1)
    idx = np.argsort(d2, axis=1)[:, :k]
    dk = np.take_along_axis(d2, idx, 1)
    w = np.exp(-(dk - dk[:, :1]) / TAU)
    p = np.zeros((len(x), V))
    np.add.at(p, (np.repeat(np.arange(len(x)), k), vals[idx].ravel()), w.ravel())
    return (1 - EPS) * p / p.sum(1, keepdims=True) + EPS / V, idx


uniform_new = np.full(len(new), 1 / len(new))
store_x, store_y = sample(mu_in, T_in, STORE_SIZE, freq)
if DOMAIN == "add":
    nx, ny = sample(mu_new, T_new, STORE_SIZE // 4, uniform_new)
    store_x, store_y = np.vstack([store_x, nx]), np.r_[store_y, ny]
test_x, test_y = (sample(mu_in, T_in, 400, freq) if DOMAIN == "in" else sample(mu_new, T_new, 400, uniform_new))

pl = p_lm(test_x)[np.arange(400), test_y]
pk_all, _ = p_knn(test_x, store_x, store_y, K)
pk = pk_all[np.arange(400), test_y]
lams = np.linspace(0, 1, 41)
ppl = np.array([np.exp(-np.mean(np.log(l * pk + (1 - l) * pl))) for l in lams])
best = ppl.argmin()

# one query context, as the cross on the page
q = np.array([[-0.2, 0.1]])
q_lm = p_lm(q)[0]
q_knn, q_idx = p_knn(q, store_x, store_y, K)
q_mix = LAM * q_knn[0] + (1 - LAM) * q_lm

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
ax[0].axvspan(0.42, 1.15, color="0.92")
ax[0].scatter(*store_x.T, c=[f"C{v}" for v in store_y], s=4, alpha=0.7)
for i in q_idx[0]:
    ax[0].plot([q[0, 0], store_x[i, 0]], [q[0, 1], store_x[i, 1]], "k-", lw=0.6, alpha=0.5)
ax[0].plot(*q[0], "kx", ms=10, mew=2)
ax[0].set(xlim=(-1.15, 1.15), ylim=(-1.1, 1.1), xlabel="context vector, dim 1", ylabel="dim 2",
          title=f"{len(store_x)} stored contexts (colour = next word)")
for v, w in enumerate(WORDS):
    ax[0].plot([], [], "o", color=f"C{v}", label=w)
ax[0].legend(fontsize=8, loc="lower left", ncol=2)
xs = np.arange(V)
ax[1].bar(xs - 0.27, q_lm, 0.25, color="0.6", label="network p_LM")
ax[1].bar(xs, q_knn[0], 0.25, color="C6", label="neighbours p_kNN")
ax[1].bar(xs + 0.27, q_mix, 0.25, color="C0", label=f"mix, λ = {LAM}")
ax[1].set(xticks=xs, xticklabels=WORDS, ylabel="probability", title="next word at the cross")
ax[1].legend(fontsize=8)
ax[2].plot(lams, ppl, "C0", lw=2, label="network + datastore")
ax[2].axhline(ppl[0], color="0.6", ls="--", label="network alone")
ax[2].plot(lams[best], ppl[best], "o", color="C2", label="best λ")
ax[2].set(xlabel="mixing weight λ", ylabel="test perplexity", title=f"test text: {DOMAIN}")
ax[2].legend(fontsize=8)

print(f"perplexity, network alone: {ppl[0]:.2f}")
print(f"perplexity at λ = {LAM}: {np.interp(LAM, lams, ppl):.2f}")
print(f"best: {ppl[best]:.2f} at λ = {lams[best]:.3f}; neighbours only: {ppl[-1]:.2f}")
plt.show()
