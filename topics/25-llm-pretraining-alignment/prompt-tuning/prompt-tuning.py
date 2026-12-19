"""Prefix tuning & prompt tuning.

A frozen two-layer toy model is steered by vectors placed in front of its input.
Compares the best real words with vectors that gradient descent may put anywhere.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TASK = "blend"        # blend, ring, ring flipped, stripes
METHOD = "prompt"     # prompt (input only), prefix (own vectors for every layer)
TOKENS = 1            # number of soft tokens, 1 to 4
STEPS = 200
SEED = 11

# the frozen model: layer 1 mixes five decision rules, layer 2 decides normal / flipped labels
RULES = {
    "ring": ((-0.75, 0.55), lambda a, b: -np.tanh(5 * (a**2 + b**2 - 0.45))),
    "xor": ((0.7, 0.65), lambda a, b: np.tanh(8 * a * b)),
    "left/right": ((-0.7, -0.55), lambda a, b: np.tanh(4 * a)),
    "up/down": ((0.05, -0.8), lambda a, b: np.tanh(4 * b)),
    "diagonal": ((0.75, -0.5), lambda a, b: np.tanh(3 * (a + b))),
}
STYLES = {"normal": (0, 0.3), "flipped": (0, -0.3)}
TASKS = {
    "blend": lambda a, b: RULES["ring"][1](a, b) + RULES["xor"][1](a, b) > 0,
    "ring": lambda a, b: RULES["ring"][1](a, b) > 0,
    "ring flipped": lambda a, b: RULES["ring"][1](a, b) < 0,
    "stripes": lambda a, b: np.sin(8.5 * a) > 0,
}
RULE_KEYS, STYLE_KEYS = np.array([r[0] for r in RULES.values()]), np.array(list(STYLES.values()))
BOX = 1.25            # soft tokens stay inside the plotted part of the embedding space


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def steer(P):
    """What the frozen layers make of the prompt: rule weights and label sign. P: (layers, tokens, 2)."""
    position = np.arange(P.shape[-2])
    # layer 1 reads early tokens, layer 2 late ones
    reads = softmax(np.stack([-1.2 * position, 1.2 * position]))
    h = np.einsum("lj,...ljd->...ld", reads, P)
    rules = softmax(-((h[..., 0, None, :] - RULE_KEYS) ** 2).sum(-1) / 0.25)
    style = softmax(-((h[..., 1, None, :] - STYLE_KEYS) ** 2).sum(-1) / 0.35)
    return rules, 4 * (style[..., 0] - style[..., 1])


def logit(P, rule_outputs):
    rules, sign = steer(P)
    return sign[..., None] * (rules @ rule_outputs.T)


def loss(P, data):
    z = logit(P, data[1])
    return np.mean(np.logaddexp(0, np.where(data[2], -z, z)), axis=-1)


def make_data(n, rng):
    X = rng.uniform(-1, 1, (n, 2))
    return X, np.stack([f(*X.T) for _, f in RULES.values()], 1), TASKS[TASK](*X.T)


def both_layers(tokens):
    return np.stack([tokens, tokens])


def best_words(words, data):
    """Hard prompt: fill the positions one after the other with the word that helps most."""
    chosen = [0] * TOKENS
    for sweep in range(2):
        for j in range(TOKENS):
            # first sweep: the empty positions behind j repeat the candidate word
            rest = (lambda i: [i] * (TOKENS - j)) if sweep == 0 else (lambda i: [i] + chosen[j + 1:])
            options = [chosen[:j] + rest(i) for i in range(len(words))]
            chosen = min(options, key=lambda c: loss(both_layers(words[c]), data))
    return words[chosen]


def tune(start, data):
    """Adam on the soft tokens only. The gradient is numerical: there are very few parameters."""
    shared = METHOD == "prompt"
    p = start.copy() if shared else both_layers(start)
    full = both_layers if shared else (lambda q: q)
    m, v, path, losses = np.zeros_like(p), np.zeros_like(p), [p.copy()], [loss(full(p), data)]
    for t in range(1, STEPS + 1):
        g = np.zeros_like(p)
        for i in np.ndindex(p.shape):
            e = np.zeros_like(p)
            e[i] = 1e-4
            g[i] = (loss(full(p + e), data) - loss(full(p - e), data)) / 2e-4
        m, v = 0.9 * m + 0.1 * g, 0.99 * v + 0.01 * g**2
        p = np.clip(p - 0.02 * m / (1 - 0.9**t) / (np.sqrt(v / (1 - 0.99**t)) + 1e-6), -BOX, BOX)
        path.append(p.copy())
        losses.append(loss(full(p), data))
    return full(p), np.array(path), losses


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
words = rng.uniform(-1, 1, (30, 2))
train, test = make_data(80, rng), make_data(1000, rng)
hard = best_words(words, train)
P, path, losses = tune(hard, train)
accuracy = [np.mean((logit(q, test[1]) > 0) == test[2]) for q in (both_layers(hard), P)]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["space", "map"], ["loss", "loss"]], figsize=(9, 7.5), height_ratios=[2, 1],
                             layout="constrained")
g = np.linspace(-1.38, 1.38, 90)
places = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
moved = np.repeat(P[None], len(places), 0)                           # loss if token 1 were moved
moved[:, 0, 0] = places
if METHOD == "prompt":                                               # both layers read the same tokens
    moved[:, 1, 0] = places
ax["space"].contourf(g, g, loss(moved, train).reshape(90, 90), 20, cmap="Blues_r")
ax["space"].plot(*words.T, ".", color="0.35", label="real words")
for table, color in [(RULES, "k"), (STYLES, "C4")]:
    for name, entry in table.items():
        ax["space"].text(*(entry[0] if table is RULES else entry), name, ha="center", va="center",
                         color=color, weight="bold")
for j, line in enumerate(path.reshape(STEPS + 1, -1, 2).transpose(1, 0, 2)):
    color = "C4" if j >= TOKENS else "C1"
    ax["space"].plot(*line.T, color=color)
    ax["space"].plot(*line[-1], "o", ms=9, color=color, label="soft tokens (end of path)" if j == 0 else None)
ax["space"].set(title="embedding space (dark = low loss)", xticks=[], yticks=[], aspect="equal")
ax["space"].legend(loc="lower left")

g = np.linspace(-1, 1, 120)
grid = np.meshgrid(g, g)
z = logit(P, np.stack([f(grid[0].ravel(), grid[1].ravel()) for _, f in RULES.values()], 1)).reshape(120, 120)
ax["map"].imshow(1 / (1 + np.exp(-z)), origin="lower", extent=(-1, 1, -1, 1), cmap="RdBu", vmin=0, vmax=1,
                 alpha=0.6)
for label, color in [(True, "C0"), (False, "C1")]:
    ax["map"].scatter(*train[0][train[2] == label].T, s=22, color=color, edgecolor="white", lw=0.5,
                      label=f"class {int(label)}")
ax["map"].set(title="what the frozen model now answers", xticks=[], yticks=[])
ax["map"].legend(loc="lower right")
for name in ("space", "map"):
    ax[name].grid(False)

ax["loss"].plot(losses, label="trained prompt")
ax["loss"].axhline(losses[0], color="C2", ls="--", label="best real words")
ax["loss"].axhline(np.log(2), color="0.4", ls=":", label="guessing")
ax["loss"].set(title=f"training loss: {TASK}, {METHOD} tuning, {TOKENS} token(s)", xlabel="training step",
               ylim=(0, None))
ax["loss"].legend()

print(f"loss           best words {losses[0]:.2f}, trained {losses[-1]:.2f}")
print(f"test accuracy  best words {accuracy[0]:.1%}, trained {accuracy[1]:.1%}")
rules, sign = steer(P)
print(f"layer 1 uses   " + ", ".join(f"{name} {w:.0%}" for name, w in zip(RULES, rules) if w > 0.05))
per_token = 4096 * (2 * 32 if METHOD == "prefix" else 1)
print(f"in a 32-layer model of width 4096: {TOKENS * per_token:,} trained numbers")
plt.show()
