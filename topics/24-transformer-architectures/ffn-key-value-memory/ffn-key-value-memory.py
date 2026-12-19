"""Feed-forward layers as key-value memories.

Trains one transformer feed-forward layer to store 36 small facts, looks at what
each memory cell reacts to and promotes, and then edits one fact with a ROME-style update.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
CELLS = 16               # number of key-value memory cells (hidden width of the feed-forward layer)
SPARSITY = 0.02          # penalty that makes cells stay silent unless they are needed
EDIT = "ROME"            # ROME (protects other facts), plain
FACT = ("France", "capital")
NEW_ANSWER = "Rome"
STEPS = 400
WIDTH = 24               # size of the token vectors
SEED = 1

FACTS = {                # subject: capital, language, currency
    "France": "Paris French euro", "Italy": "Rome Italian euro", "Spain": "Madrid Spanish euro",
    "Germany": "Berlin German euro", "Austria": "Vienna German euro", "Japan": "Tokyo Japanese yen",
    "Mexico": "MexicoCity Spanish peso", "Chile": "Santiago Spanish peso",
    "Brazil": "Brasilia Portuguese real",
    "Egypt": "Cairo Arabic pound", "UK": "London English pound", "USA": "Washington English dollar",
}
RELATIONS = ["capital", "language", "currency"]
prompts = [(s, r) for r in RELATIONS for s in FACTS]
answers = [FACTS[s].split()[RELATIONS.index(r)] for s, r in prompts]
vocab = sorted(set(answers))
target = np.array([vocab.index(a) for a in answers])
rng = np.random.default_rng(SEED)


def unit(n):
    v = rng.normal(size=(n, WIDTH))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# What attention has gathered at the last position: the subject vector plus the relation vector.
subjects, relations, unembed = unit(len(FACTS)), unit(3), unit(len(vocab))
x = np.array([subjects[list(FACTS).index(s)] + relations[RELATIONS.index(r)] for s, r in prompts])


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def train():
    """Full-batch Adam on cross-entropy. Rows of K are keys, rows of V are values."""
    K, b = rng.normal(0, 1, (CELLS, WIDTH)), np.zeros(CELLS)
    V = rng.normal(0, 0.3, (CELLS, WIDTH))
    params, m, v = [K, b, V], [0, 0, 0], [0, 0, 0]
    for t in range(1, STEPS + 1):
        a = np.maximum(x @ K.T + b, 0)
        d_logits = (softmax(a @ V @ unembed.T) - np.eye(len(vocab))[target]) / len(x)
        d_out = d_logits @ unembed
        d_act = (d_out @ V.T + SPARSITY * np.linalg.norm(V, axis=1) / len(x)) * (a > 0)
        for i, g in enumerate([d_act.T @ x, d_act.sum(0), a.T @ d_out]):
            m[i], v[i] = 0.9 * m[i] + 0.1 * g, 0.999 * v[i] + 0.001 * g**2
            params[i] -= 0.03 * (m[i] / (1 - 0.9**t)) / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8)
    return K, b, V


def edit(V, a, row, new):
    """Rank-one change of V so that this activation pattern now gives the new answer."""
    k = a[row]
    out = k @ V
    logits = out @ unembed.T
    push = unembed[new] - unembed[target[row]]
    need = 4 + logits.max() - logits[new]                       # new answer wins by a clear margin
    wanted = out + push * need / (push @ unembed[new])
    C = a.T @ a / len(a) + 1e-2 * np.eye(CELLS) if EDIT == "ROME" else np.eye(CELLS)
    direction = np.linalg.solve(C, k)                           # the part of k that other facts do not use
    return V + np.outer(direction / (direction @ k), wanted - out)


K, b, V = train()
act = np.maximum(x @ K.T + b, 0)
p = softmax(act @ V @ unembed.T)
row, new = prompts.index(FACT), vocab.index(NEW_ANSWER)
V2 = edit(V, act, row, new)
p2 = softmax(act @ V2 @ unembed.T)
others = np.arange(len(x)) != row

# --- look inside -------------------------------------------------------
strength = act * np.linalg.norm(V, axis=1)                      # what each cell adds to the output, in size
order = np.argsort(-strength.max(0))
cell = np.argmax(strength[row])                      # the cell that matters most for the edited fact
promoted = V[cell] @ unembed.T                                  # the value vector read as scores for words

fig, ax = plt.subplot_mosaic([["map", "keys"], ["map", "words"], ["map", "edit"]], figsize=(10, 8.5),
                             width_ratios=[1.1, 1], layout="constrained")
ax["map"].imshow(strength[:, order], aspect="auto")
ax["map"].set(title="which cell reacts to which prompt", xlabel="memory cell (strongest first)",
              yticks=range(len(x)), yticklabels=[f"{s}, {r}" for s, r in prompts])
ax["map"].grid(False)
for h in (11.5, 23.5):
    ax["map"].axhline(h, color="0.5", lw=1)
top = np.argsort(-strength[:, cell])[:6]
ax["keys"].barh([", ".join(prompts[i]) for i in top][::-1], strength[top, cell][::-1], color="C0")
ax["keys"].set_title("key: prompts that switch one cell on")
top = np.argsort(-promoted)[:6]
ax["words"].barh([vocab[i] for i in top][::-1], promoted[top][::-1], color="C1")
ax["words"].set_title("value: words the same cell promotes")
change = abs(p2 - p).sum(1) / 2
ax["edit"].bar(range(len(x)), change, color=["C7" if i == row else "0.6" for i in range(len(x))])
ax["edit"].set(title=f"edit to \"{NEW_ANSWER}\": change of every answer", xlabel="prompt (red = edited)",
               ylim=(0, 1.05))

print(f"facts recalled            {(p.argmax(1) == target).mean():.0%} with {CELLS} cells")
print(f"cells active per prompt   {(act > 0).sum(1).mean():.1f}")
print(f"before: {', '.join(FACT)}  ->  {vocab[p[row].argmax()]} ({p[row].max():.2f})")
print(f"after:  {', '.join(FACT)}  ->  {vocab[p2[row].argmax()]} ({p2[row].max():.2f})")
print(f"other facts still right   {(p2.argmax(1) == target)[others].mean():.0%}")
plt.show()
