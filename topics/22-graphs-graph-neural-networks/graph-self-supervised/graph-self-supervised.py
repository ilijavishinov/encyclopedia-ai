"""Self-supervised learning on graphs: DGI, GraphCL & GraphMAE.

A small graph network plays one of three games without labels: spot the fake (DGI), find your twin
(contrast) or fill in the blank (mask). Then a linear classifier on the frozen numbers shows what it learned.
"""
import numpy as np
import matplotlib.pyplot as plt

# --- knobs (same as on the page) ---
DAMAGE = 0.5          # share of links and words removed (twin) or of articles blanked (blank)
LABELS = 1            # labelled articles per topic in the final test
STEPS = 80
SEED = 5

N, TOPICS, WIDTH = 96, 4, 8
WORDS = 24 + 16       # six typical words per topic, then filler words
rng = np.random.default_rng(SEED)


def encyclopedia():
    topic = np.arange(N) * TOPICS // N
    upper = np.triu(rng.uniform(size=(N, N)) < np.where(topic[:, None] == topic, 0.12, 0.014), 1)
    p = np.full((N, WORDS), 0.06)
    p[np.arange(WORDS) // 6 == topic[:, None]] = 0.3
    p[:, 24:] = 0.5
    words = (rng.uniform(size=p.shape) < p).astype(float)
    return (upper | upper.T).astype(float), words - words.mean(0), topic


def scaled(links):
    s = links + np.eye(N)
    return s / np.sqrt(np.outer(s.sum(1), s.sum(1)))


def encode(a, x, w):
    """Average twice over the neighbours, squeeze the words into 8 numbers, bend (leaky ReLU)."""
    h = a @ (a @ (x @ w))
    return np.where(h > 0, h, 0.25 * h)


def encode_grad(a, x, h, dh):
    return x.T @ (a @ (a @ (dh * np.where(h > 0, 1, 0.25))))


def length(x):
    return np.linalg.norm(x, axis=1, keepdims=True) + 1e-9


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def spot_the_fake(w, b):
    """DGI: does a node fit the summary of the graph? Fakes are nodes with somebody else's words."""
    fake = words[rng.permutation(N)]
    h, g = encode(A, words, w), encode(A, fake, w)
    s = h.mean(0)
    v = b @ s
    e_real, e_fake = (sigmoid(h @ v) - 1) / (2 * N), sigmoid(g @ v) / (2 * N)
    dv = h.T @ e_real + g.T @ e_fake
    dh = np.outer(e_real, v) + b.T @ dv / N
    return [encode_grad(A, words, h, dh) + encode_grad(A, fake, g, np.outer(e_fake, v)), np.outer(dv, s)]


def find_your_twin(w, temperature=0.5):
    """Contrast: in two damaged copies of the graph, every node must recognise itself."""
    copies = []
    for _ in range(2):
        keep = np.triu(rng.uniform(size=(N, N)) >= DAMAGE, 1)
        a, x = scaled(links * (keep | keep.T)), words * (rng.uniform(size=WORDS) >= DAMAGE)
        h = encode(a, x, w)
        copies.append((a, x, h, h / length(h)))
    e = np.exp(copies[0][3] @ copies[1][3].T / temperature)
    g = (e / e.sum(1, keepdims=True) + e / e.sum(0) - 2 * np.eye(N)) / (2 * N * temperature)
    total = 0
    for (a, x, h, u), d in zip(copies, (g @ copies[1][3], g.T @ copies[0][3])):
        total = total + encode_grad(a, x, h, (d - u * (d * u).sum(1, keepdims=True)) / length(h))
    return [total]


def fill_in_the_blank(w, v, blank):
    """GraphMAE: hide the words of some nodes, rebuild them from the neighbours (scaled cosine error)."""
    m = (rng.uniform(size=N) < max(DAMAGE, 0.03))[:, None]
    x = np.where(m, blank, words)
    h = encode(A, x, w)
    z = A @ np.where(m, 0, h)
    out = z @ v
    cos = (out * words).sum(1, keepdims=True) / length(out) / length(words)
    d = -2 * (1 - cos) * m / max(m.sum(), 1) * (words / length(out) / length(words) - cos * out / length(out)**2)
    dh = np.where(m, 0, A @ (d @ v.T))
    inner = A @ (A @ (dh * np.where(h > 0, 1, 0.25)))
    return [x.T @ inner, z.T @ d, ((inner @ w.T) * m).sum(0)]


def play(game, params, rate):
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    for t in range(1, STEPS + 1):
        for i, g in enumerate(game(*params)):                       # Adam
            m[i], v[i] = 0.9 * m[i] + 0.1 * g, 0.999 * v[i] + 0.001 * g * g
            params[i] = params[i] - rate * m[i] / (1 - 0.9**t) / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8)
    return encode(A, words, params[0])


def linear_probe(z, repeats=30):
    """Freeze the numbers, fit a linear classifier on a few labelled nodes, test on the rest."""
    z = z / length(z)
    z = np.c_[(z - z.mean(0)) / (z.std(0) + 1e-9) / np.sqrt(z.shape[1]), np.ones(N)]
    draw, hits = np.random.default_rng(1), []
    for _ in range(repeats):
        train = np.concatenate([draw.permutation(np.flatnonzero(topic == k))[:LABELS] for k in range(TOPICS)])
        test = np.setdiff1d(np.arange(N), train)
        target = np.eye(TOPICS)[topic[train]] - 1 / TOPICS
        penalty = 0.01 * len(train) * np.eye(z.shape[1])
        w = np.linalg.solve(z[train].T @ z[train] + penalty, z[train].T @ target)
        hits.append(np.mean((z[test] @ w).argmax(1) == topic[test]))
    return np.mean(hits)


links, words, topic = encyclopedia()
A = scaled(links)
start = rng.normal(0, 0.3, (WORDS, WIDTH))
seen = {
    "the article's own words": words,
    "plain averaging (40 numbers)": A @ A @ words,
    "untrained network": encode(A, words, start),
    "spot the fake (DGI)": play(spot_the_fake, [start, np.eye(WIDTH) + rng.normal(0, 0.1, (WIDTH, WIDTH))], 0.02),
    "find your twin (contrast)": play(find_your_twin, [start], 0.03),
    "fill in the blank (mask)": play(fill_in_the_blank, [start, rng.normal(0, 0.1, (WIDTH, WORDS)), np.zeros(WORDS)], 0.03),
}
score = {name: linear_probe(z) for name, z in seen.items()}
print(f"right topic for the other articles, {LABELS} label(s) per topic, damage {DAMAGE:.0%}:")
for name, s in score.items():
    print(f"  {name:30s} {s:5.0%}")

fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
for ax, name in zip(axes.flat, list(seen)[2:5]):
    z = seen[name] / length(seen[name])
    u, s, _ = np.linalg.svd(z - z.mean(0), full_matrices=False)     # 8 numbers -> 2 for the picture
    for k, label in enumerate(["physics", "cooking", "football", "music"]):
        ax.scatter(*(u[topic == k, :2] * s[:2]).T, color=f"C{[0, 2, 3, 4][k]}", label=label, edgecolor="w")
    ax.set(title=name, xlabel="main direction 1", ylabel="main direction 2")
axes[0, 0].legend()
ax = axes[1, 1]
bars = ax.barh(list(score), list(score.values()), color=["0.6"] * 3 + ["C5"] * 3)
ax.bar_label(bars, [f"{s:.0%}" for s in score.values()], padding=4)
ax.axvline(0.25, color="k", ls="--", lw=1)
ax.set(title=f"Right topic after {LABELS} label(s) per topic\n(dashed: guessing)", xlim=(0, 1), xlabel="share correct")
ax.invert_yaxis()
plt.show()
