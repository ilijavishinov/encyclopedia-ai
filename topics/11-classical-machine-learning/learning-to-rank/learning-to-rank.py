"""Learning to rank.

Trains the same linear scorer with pointwise, pairwise (RankNet), LambdaRank and
listwise (ListNet) forces and compares the rankings with NDCG.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "LambdaRank"        # ranked list shown: pointwise, RankNet, LambdaRank, ListNet
QUERY = 0                    # which test query is shown
K = 3                        # NDCG cut-off
QUERY_DIFFERENCES = 1.0      # 0: all queries are alike, 2: very different
TRAIN, TEST, PAGES, STEPS = 60, 400, 12, 250
SEED = 3

rng = np.random.default_rng(SEED)


def sample(queries):
    """Text match separates junk from acceptable pages, authority separates acceptable from excellent ones.

    Queries with a high h match many pages although few of those pages are good.
    """
    h = QUERY_DIFFERENCES * rng.normal(size=(queries, 1))
    a, b = rng.normal(size=(2, queries, PAGES))
    noise = 0.5 * rng.normal(size=(3, queries, PAGES))
    relevant = a + noise[0] >= 0.35 + 0.5 * h
    grade = relevant * (1 + (b + noise[1] > 0) + (b + noise[2] > 0.9))
    return np.stack([a + h, b], axis=-1), grade


def positions(S):
    return (-S).argsort(axis=1, kind="stable").argsort(axis=1)      # 0 = top of the list


def discount(position):
    return np.where(position < K, 1 / np.log2(position + 2), 0)


def dcg(G, S):
    return ((2.0**G - 1) * discount(positions(S))).sum(axis=1)


def ndcg(G, S):
    ideal = dcg(G, G)
    return np.divide(dcg(G, S), ideal, out=np.full(len(G), np.nan), where=ideal > 0)


def softmax(S):
    E = np.exp(S - S.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


def forces(method, G, S):
    """How strongly each page's score is pushed up (+) or down (-)."""
    if method == "pointwise":
        return (G - S) / 4
    if method == "ListNet":
        return softmax(G) - softmax(S)
    better = G[:, :, None] > G[:, None, :]                          # pairs (i, j) with grade i > grade j
    push = better / (1 + np.exp(S[:, :, None] - S[:, None, :]))
    if method == "LambdaRank":                                      # times the change in NDCG if i and j swap
        gain, disc = 2.0**G - 1, discount(positions(S))
        change = np.abs((gain[:, :, None] - gain[:, None, :]) * (disc[:, :, None] - disc[:, None, :]))
        push *= change / np.maximum(dcg(G, G), 1)[:, None, None]
    else:
        push /= PAGES
    return push.sum(axis=2) - push.sum(axis=1)


def train(method, X, G):
    """Adam on the weights of score = w1 * text match + w2 * authority (+ offset, only for pointwise)."""
    w, m, v = np.array([-0.05, 0.005, 0.0]), np.zeros(3), np.zeros(3)
    for t in range(1, STEPS + 1):
        F = forces(method, G, X @ w[:2] + w[2])
        g = np.r_[np.einsum("qp,qpf->f", F, X), F.sum() if method == "pointwise" else 0] / len(X) - 1e-3 * w
        m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g**2
        rate = 0.06 * (1 - t / (STEPS + 20))
        w = w + rate * m / (1 - 0.9**t) / (np.sqrt(v / (1 - 0.99**t)) + 1e-8)
    return w


def pairs_right(G, S):
    better = G[:, :, None] > G[:, None, :]
    return (S[:, :, None] > S[:, None, :])[better].mean()


X, G = sample(TRAIN)
X_test, G_test = sample(TEST)
colors = {"pointwise": "C3", "RankNet": "C0", "LambdaRank": "C2", "ListNet": "C6"}
weights = {name: train(name, X, G) for name in colors}
scores = {name: X_test @ w[:2] + w[2] for name, w in weights.items()}
angles = np.linspace(-45, 150, 118)
mixes = np.stack([np.cos(np.radians(angles)), np.sin(np.radians(angles))])
quality = [np.nanmean(ndcg(G_test, X_test @ mix)) for mix in mixes.T]

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.4), layout="constrained")
S, g = scores[METHOD][QUERY], G_test[QUERY]
order = (-S).argsort(kind="stable")
push = forces(METHOD, G_test[[QUERY]], S[None])[0]
place = np.arange(1, PAGES + 1)
top.axvspan(0.4, K + 0.5, color="C0", alpha=0.08)
bars = top.bar(place, np.maximum(2.0 ** g[order] - 1, 0.1), color=np.array(["0.6", "C3", "C1", "C4"])[g[order]])
top.bar_label(bars, [f"grade {v}" for v in g[order]], fontsize=8)
for r, f in zip(place, 1.1 * push[order] / max(abs(push).max(), 1e-9)):
    top.annotate("", (r, -1.6 + f), (r, -1.6 - f),
                 arrowprops={"arrowstyle": "->", "color": "C2" if f > 0 else "0.4", "lw": 2})
top.axhline(0, color="0.5", lw=1)
top.set(title=f"{METHOD}: one ranked list and how training pushes its pages (shaded: counts for NDCG@{K})",
        xlabel="position", ylabel="points", xticks=place, yticks=[0, 1, 3, 7], ylim=(-3, 8.2))
bottom.plot(angles, quality, "k", label="every possible mix")
for name, w in weights.items():
    angle = np.degrees(np.arctan2(w[1], w[0]))
    bottom.axvline(angle, color=colors[name], ls="--", lw=1)
    bottom.plot(angle, np.nanmean(ndcg(G_test, scores[name])), "o", color=colors[name], ms=10, label=name)
bottom.set(title=f"mean NDCG@{K} on {TEST} new queries", xlabel="direction of the weights")
bottom.set_xticks([0, 45, 90], ["text match only", "half and half", "authority only"])
bottom.legend()

print(f"{'method':<12}{'text match':>11}{'authority':>11}{f'NDCG@{K}':>10}{'pairs right':>13}")
for name, w in weights.items():
    print(f"{name:<12}{w[0]:>11.2f}{w[1]:>11.2f}{np.nanmean(ndcg(G_test, scores[name])):>10.3f}"
          f"{pairs_right(G_test, scores[name]):>13.1%}")
print(f"best possible mix: NDCG@{K} = {max(quality):.3f}")
plt.show()
