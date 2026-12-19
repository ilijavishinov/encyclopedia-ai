"""Masked generative models: reveal a picture in a few rounds, best guesses first.

A perfect token predictor for a small world of coloured shapes is used to generate
pictures MaskGIT-style, and to measure how quality depends on the number of rounds.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ROUNDS = 8
TAU = 4.0            # randomness of the ranking: 0 = most confident first, np.inf = random order
SCHEDULE = "cosine"  # cosine, linear, early (many tokens first)
RUNS = 200           # test pictures per point of the curve
SEED = 1

S, N, COLOURS, NOISE = 12, 144, 4, 0.02     # colour 0 is the background
rng = np.random.default_rng(SEED)

SHAPES = {name: np.array(list(bits), int).reshape(7, 7) for name, bits in {
    "ring": "0011100011111011000111100011110001101111100011100",
    "plus": "0011100001110011111111111111111111100111000011100",
    "cross": "1100011111011101111100011100011111011101111100011",
    "frame": "1111111111111111000111100011110001111111111111111",
    "diamond": "0001000001110001111101111111011111000111000001000",
    "bars": "1111111111111100000000000000000000011111111111111"}.items()}

# every possible picture: shape x position x colour
world, shape_of = [], []
for k, shape in enumerate(SHAPES.values()):
    for row in range(6):
        for col in range(6):
            for colour in (1, 2, 3):
                picture = np.zeros((S, S), int)
                picture[row:row + 7, col:col + 7] = colour * shape
                world.append(picture.ravel())
                shape_of.append(k)
world, shape_of = np.array(world), np.array(shape_of)
one_hot = np.eye(COLOURS)[world]            # pictures x tokens x colours
HIT, MISS = np.log(1 - NOISE + NOISE / COLOURS), np.log(NOISE / COLOURS)


def predict(tokens):
    """Perfect model: weigh all possible pictures by how well they fit the visible tokens (-1 = hidden)."""
    visible = tokens >= 0
    hits = (world[:, visible] == tokens[visible]).sum(1)
    score = hits * HIT + (visible.sum() - hits) * MISS
    weight = np.exp(score - score.max())
    return (1 - NOISE) * np.tensordot(weight / weight.sum(), one_hot, axes=1) + NOISE / COLOURS


def still_hidden(progress):
    """Share of tokens that stay hidden at this point (progress runs from 0 to 1)."""
    if SCHEDULE == "cosine":
        return np.cos(np.pi / 2 * progress)
    return 1 - progress if SCHEDULE == "linear" else 1 - np.sqrt(1 - (1 - progress) ** 2)


def generate(rounds, history=None):
    tokens = np.full(N, -1)
    for t in range(1, rounds + 1):
        p = predict(tokens)
        if history is not None:
            history.append((p, tokens.copy()))
        hidden = np.flatnonzero(tokens < 0)
        draws = (rng.random((len(hidden), 1)) > p[hidden].cumsum(1)).sum(1).clip(0, COLOURS - 1)
        gumbel = rng.gumbel(size=len(hidden))
        if np.isinf(TAU):
            rank = gumbel
        else:
            rank = np.log(p[hidden, draws]) + TAU * (1 - t / rounds) * gumbel
        keep_hidden = 0 if t == rounds else min(len(hidden) - 1, int(np.ceil(still_hidden(t / rounds) * N - 1e-9)))
        best = np.argsort(-rank)[:len(hidden) - keep_hidden]
        tokens[hidden[best]] = draws[best]  # all other draws are thrown away
    if history is not None:
        history.append((None, tokens.copy()))
    return tokens


def agreement(tokens):
    """Tokens that agree with the best-fitting perfect picture, and the shape of that picture."""
    hits = (world == tokens).sum(1)
    return hits.max(), shape_of[hits.argmax()]


# --- compute ------------------------------------------------------------
real = world[rng.integers(len(world), size=2000)]
real = np.where(rng.random(real.shape) < NOISE, rng.integers(0, COLOURS, real.shape), real)
limit = np.quantile([agreement(x)[0] for x in real], 0.01)     # 99% of real pictures reach this
history = []
generate(ROUNDS, history)
budgets = sorted({1, 2, 3, 4, 6, 8, 12, 16, ROUNDS})
proper, variety = {}, {}
for rounds in budgets:
    results = [agreement(generate(rounds)) for _ in range(RUNS)]
    proper[rounds] = np.mean([hits >= limit for hits, _ in results])
    share = np.bincount([k for _, k in results], minlength=6) / RUNS
    variety[rounds] = np.exp(-sum(q * np.log(q) for q in share if q > 0))

# --- draw ---------------------------------------------------------------
palette = plt.matplotlib.colors.ListedColormap(["0.85", "white", "C0", "C1", "C2"])
rgb = np.array([plt.matplotlib.colors.to_rgb(c) for c in ["white", "C0", "C1", "C2"]])
steps = np.unique(np.linspace(0, ROUNDS, min(ROUNDS + 1, 6)).astype(int))
fig = plt.figure(figsize=(9, 7), layout="constrained")
top, low = fig.subfigures(2, 1, height_ratios=[1.5, 1])
axes = top.subplots(2, len(steps), squeeze=False)
for column, t in enumerate(steps):
    axes[0, column].imshow(history[t][1].reshape(S, S), cmap=palette, vmin=-1, vmax=3)
    axes[0, column].set_title(f"after round {t}" if t else "start")
    if history[t][0] is not None:
        axes[1, column].imshow((history[t][0] @ rgb).reshape(S, S, 3).clip(0, 1))
for ax in axes.flat:
    ax.set(xticks=[], yticks=[])
    ax.grid(False)
axes[1, -1].set_axis_off()
axes[0, 0].set_ylabel("tokens (grey = hidden)")
axes[1, 0].set_ylabel("model's expectation")
left, right = low.subplots(1, 2)
left.plot(budgets, [100 * proper[b] for b in budgets], "o-", color="C6", label="generated")
left.axhline(99, color="0.4", ls="--", label="real pictures")
left.axvline(ROUNDS, color="k", ls=":")
left.set(title=f"proper pictures ({SCHEDULE}, τ = {TAU})", xlabel="rounds", ylabel="%", ylim=(0, 105))
left.legend(loc="lower right")
r = np.linspace(0, 1, ROUNDS + 1)
right.plot(r, 100 * (1 - still_hidden(r)), "o-")
right.set(title="schedule", xlabel="progress t / T", ylabel="% visible")

print(f"{ROUNDS} rounds, τ = {TAU}, {SCHEDULE} schedule, {len(world)} possible pictures")
print("rounds                      " + "".join(f"{b:>6}" for b in budgets))
print("proper pictures             " + "".join(f"{proper[b]:>6.0%}" for b in budgets))
print("variety (shapes used, of 6) " + "".join(f"{variety[b]:>6.1f}" for b in budgets))
print(f"speed-up over one token at a time: {N / ROUNDS:.0f}x")
plt.show()
