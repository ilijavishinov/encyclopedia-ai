"""Wide & Deep, DLRM and DCN on a toy click-prediction task.

Trains five click models on three categorical features and compares them on
ordinary pairs, on memorable exceptions and on pairs that never occurred.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MODEL = "wide & deep"   # model whose predictions are drawn: any of MODELS
EXAMPLES = 8000
EXCEPTION_STRENGTH = 4  # how far the exceptions deviate from the rule (in logits)
D = 3                   # embedding size
EPOCHS = 12
SEED = 22
MODELS = ["wide", "deep", "wide & deep", "DLRM", "DCN-V2"]
COLORS = ["C1", "C2", "C0", "C6", "C3"]
GROUPS, ADS, HOURS, TYPES, HIDDEN, BATCH = 24, 24, 3, 3, 16, 64

rng = np.random.default_rng(SEED)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

# --- a toy world: matching types click more, plus a few frequent exceptions ---
kind = np.arange(24) * TYPES // 24                     # hidden type of every user group and of every ad
logit = (-0.8 + rng.normal(0, 0.3, (GROUPS, 1)) + rng.normal(0, 0.3, ADS)
         + np.where(kind[:, None] == kind, 2, -2) + rng.normal(0, 0.15, (GROUPS, ADS)))
exception = np.zeros((GROUPS, ADS), bool)
exception.flat[rng.permutation(GROUPS * ADS)[:14]] = True
logit += exception * np.where(logit > -0.8, -EXCEPTION_STRENGTH, EXCEPTION_STRENGTH)
seen = exception | (rng.random((GROUPS, ADS)) > 0.35)
truth = logit[:, :, None] + rng.normal(0, 0.4, HOURS)

often = rng.random(EXAMPLES) < 0.1                     # one example in ten is an exception
pair = np.where(often, rng.choice(np.flatnonzero(exception), EXAMPLES),
                rng.choice(np.flatnonzero(seen), EXAMPLES))
X = np.c_[pair // ADS, pair % ADS, rng.integers(0, HOURS, EXAMPLES)]
y = (rng.random(EXAMPLES) < sigmoid(truth[tuple(X.T)])).astype(float)
everything = np.stack(np.meshgrid(range(GROUPS), range(ADS), range(HOURS), indexing="ij"), -1).reshape(-1, 3)


def new_model(name):
    r, n = np.random.default_rng(0), 3 * D
    p = {"bias": np.zeros(1)}
    if "wide" in name:                                 # one weight per ID and per (group AND ad)
        p |= {"w0": np.zeros(GROUPS), "w1": np.zeros(ADS), "w2": np.zeros(HOURS),
              "cross": np.zeros((GROUPS, ADS))}
    if name != "wide":
        p |= {f"e{j}": r.normal(0, 0.1, (size, D)) for j, size in enumerate([GROUPS, ADS, HOURS])}
    if name == "DCN-V2":
        p |= {"C0": r.normal(0, 0.1, (n, n)), "c0": np.zeros(n),
              "C1": r.normal(0, 0.1, (n, n)), "c1": np.zeros(n), "out": r.normal(0, 0.1, n)}
    elif name != "wide":
        m = n + 3 * (name == "DLRM")                   # DLRM adds the three dot products to the MLP input
        p |= {"W": r.normal(0, np.sqrt(2 / (m + HIDDEN)), (m, HIDDEN)), "h": np.zeros(HIDDEN),
              "out": r.normal(0, np.sqrt(2 / HIDDEN), HIDDEN)}
    return p


def run(p, name, X, y=None):
    """The logits, or (if y is given) the gradients of the mean log loss."""
    z = p["bias"][0] + np.zeros(len(X))
    ids = X.T
    if "wide" in name:
        z = z + sum(p[f"w{j}"][ids[j]] for j in range(3)) + p["cross"][ids[0], ids[1]]
    if name != "wide":
        e = [p[f"e{j}"][ids[j]] for j in range(3)]
        x0 = np.hstack(e)
        if name == "DCN-V2":                           # x_next = x0 * (x W + b) + x
            mix0 = x0 @ p["C0"] + p["c0"]
            x1 = x0 * mix0 + x0
            mix1 = x1 @ p["C1"] + p["c1"]
            last = x0 * mix1 + x1
        else:
            dots = [(e[a] * e[b]).sum(1) for a, b in [(0, 1), (0, 2), (1, 2)]] if name == "DLRM" else []
            inputs = np.column_stack([x0, *dots])
            last = np.maximum(0, inputs @ p["W"] + p["h"])
        z = z + last @ p["out"]
    if y is None:
        return z
    err = (sigmoid(z) - y) / len(y)
    g = {k: np.zeros_like(v) for k, v in p.items()}
    g["bias"][0] = err.sum()
    if "wide" in name:
        for j in range(3):
            np.add.at(g[f"w{j}"], ids[j], err)
        np.add.at(g["cross"], (ids[0], ids[1]), err)
        g["cross"] += 2e-4 * p["cross"]
    if name != "wide":
        g["out"] = last.T @ err
        back = err[:, None] * p["out"]
        if name == "DCN-V2":
            b1 = back * x0
            g["C1"], g["c1"] = x1.T @ b1, b1.sum(0)
            down = back + b1 @ p["C1"].T
            b0 = down * x0
            g["C0"], g["c0"] = x0.T @ b0, b0.sum(0)
            dx = back * mix1 + down * mix0 + down + b0 @ p["C0"].T
        else:
            back = back * (last > 0)
            g["W"], g["h"] = inputs.T @ back, back.sum(0)
            d_in = back @ p["W"].T
            dx = d_in[:, :3 * D].copy()
            for k, (a, b) in enumerate([(0, 1), (0, 2), (1, 2)] if name == "DLRM" else []):
                dx[:, a * D:a * D + D] += d_in[:, [3 * D + k]] * e[b]
                dx[:, b * D:b * D + D] += d_in[:, [3 * D + k]] * e[a]
        for j in range(3):
            np.add.at(g[f"e{j}"], ids[j], dx[:, j * D:j * D + D])
            g[f"e{j}"] += 5e-4 * p[f"e{j}"]
    return g


def excess_loss(p, name):
    """Expected log loss minus the best possible one: seen pairs, exceptions, never-seen pairs, all."""
    z, best, prob = run(p, name, everything).reshape(truth.shape), truth, sigmoid(truth)
    loss = (np.logaddexp(0, z) - prob * z) - (np.logaddexp(0, best) - prob * best)
    return [loss[mask].mean() for mask in (seen & ~exception, exception, ~seen, np.ones_like(seen))]


def train(name):
    p, r = new_model(name), np.random.default_rng(5)
    m, v = [{k: np.zeros_like(a) for k, a in p.items()} for _ in range(2)]
    step, history = 0, [excess_loss(p, name)]
    for _ in range(EPOCHS):
        for rows in np.split(r.permutation(EXAMPLES), range(BATCH, EXAMPLES, BATCH)):
            step += 1
            for k, g in run(p, name, X[rows], y[rows]).items():       # Adam
                m[k] += 0.1 * (g - m[k])
                v[k] += 0.001 * (g**2 - v[k])
                p[k] -= 0.01 * (m[k] / (1 - 0.9**step)) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
        history.append(excess_loss(p, name))
    return p, np.array(history)


# --- compute ------------------------------------------------------------
results = {name: train(name) for name in MODELS}
shown = sigmoid(run(results[MODEL][0], MODEL, everything)).reshape(truth.shape).mean(2)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["truth", "model"], ["bars", "curve"]], figsize=(9, 8), height_ratios=[1.5, 1],
                             layout="constrained")
for key, table, title in [("truth", sigmoid(truth).mean(2), "true click probability"),
                          ("model", shown, f"predicted by {MODEL}")]:
    image = ax[key].imshow(table, vmin=0, vmax=1)
    ax[key].plot(*np.argwhere(~seen).T[::-1], ".", color="C1", ms=3, label="never in the training data")
    ax[key].plot(*np.argwhere(exception).T[::-1], "o", mfc="none", mec="C7", mew=2, ms=11, label="exception")
    ax[key].set(title=title, xlabel="ad", ylabel="user group")
    ax[key].grid(False)
ax["truth"].legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncols=2)
fig.colorbar(image, ax=ax["model"], shrink=0.8)
for j, (name, color) in enumerate(zip(MODELS, COLORS)):
    history = results[name][1]
    ax["bars"].bar(np.arange(3) + 0.17 * (j - 2), history[-1, :3], 0.16, color=color, label=name)
    ax["curve"].plot(history[:, 3], color=color, lw=3 if name == MODEL else 1.6)
ax["bars"].set_xticks(range(3), ["seen pairs", "exceptions", "never-seen pairs"])
ax["bars"].set(title="log loss above the best possible")
ax["bars"].legend()
ax["curve"].set(title="all pairs, during training", xlabel="epoch", ylim=(0, None))

print(f"{'excess log loss':<16}{'parameters':>11}{'seen':>8}{'exceptions':>12}{'never seen':>12}{'all':>8}")
for name, (p, history) in results.items():
    size, (a, b, c, total) = sum(v.size for v in p.values()), history[-1]
    print(f"{name:<16}{size:>11}{a:>8.3f}{b:>12.3f}{c:>12.3f}{total:>8.3f}")
plt.show()
