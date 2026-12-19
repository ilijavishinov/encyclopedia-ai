"""Scaled dot-product attention.

Scores every (query, key) pair of words, turns each row into weights with a
softmax, and draws where one word "looks". The scores are hand-built, as on
the page, so that each head behaves in a way you can interpret.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Rectangle

# --- knobs (same as on the page) ---------------------------------------
SENTENCE = "the animal did not cross the street because it was too tired"
HEAD = "coreference"  # coreference, previous, verb, uniform
TEMPERATURE = 1.0     # plays the role of sqrt(d_k): larger = more spread out
CAUSAL = True         # a decoder may only look at earlier words
QUERY = "it"          # the word whose attention is drawn on top

NOUNS = {"animal", "street", "trophy", "suitcase", "cat", "mat"}
ANIMATE = {"animal", "cat", "tired", "slept"}
VERBS = {"did", "cross", "was", "fit", "sat", "slept"}
PRONOUNS = {"it"}
SIZED = {"trophy", "big"}
PLACES = {"street", "in", "suitcase", "on", "mat"}

words = SENTENCE.split()
n = len(words)


def score(i, j):
    """How well key j answers query i (the role of q_i . k_j in a trained model)."""
    q, k = words[i], words[j]
    if HEAD == "coreference":
        if q not in PRONOUNS:
            return 3 if i == j else 0
        s = 4 * (k in NOUNS) - 0.5 * (k in PLACES)
        clue = next((w for w in words[i + 1:] if w in {"tired", "big", "slept"}), None)
        if clue in {"tired", "slept"}:
            s += 3 * (k in ANIMATE)   # only living things get tired
        if clue == "big":
            s += 3 * (k in SIZED)
        return s
    if HEAD == "previous":
        return 5 if j == i - 1 else 1.5 if j == i else -0.3 * abs(i - j)
    if HEAD == "verb":
        if q in VERBS:
            return 4 * (k in NOUNS) * (1 if j < i else 0.2) + 2 * (k in PRONOUNS) * (j < i)
        if q in NOUNS | PRONOUNS:
            return 4 * (k in VERBS) * (1 if j > i else 0.3)
        return 2 if i == j else 0
    return 0                          # uniform: a plain average


# --- compute ------------------------------------------------------------
scores = np.array([[score(i, j) for j in range(n)] for i in range(n)], dtype=float)
if CAUSAL:
    scores[np.triu_indices(n, k=1)] = -np.inf     # the mask: weight exp(-inf) = 0
z = scores / TEMPERATURE
weights = np.exp(z - z.max(axis=1, keepdims=True))
weights /= weights.sum(axis=1, keepdims=True)     # softmax over the keys

q = words.index(QUERY)
row = weights[q]
entropy = -sum(p * np.log2(p) for p in row if p > 0)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 9), height_ratios=[1, 2.6], layout="constrained")
for j, w in enumerate(row):
    if w > 0.01 and j != q:
        top.add_patch(Arc(((q + j) / 2, 0.1), abs(q - j), 0.25 * abs(q - j), theta1=0, theta2=180,
                          lw=1 + 10 * w, color="C0", alpha=min(1, 0.15 + 1.2 * w)))
    top.text(j, 0, words[j], ha="center", va="center", weight="bold" if j == q else "normal", color="C1" if j == q else "black")
    if w > 0.05:
        top.text(j, -0.17, f"{w:.2f}", ha="center", va="center", fontsize=8, color="dimgray")
top.set(title=f'where "{QUERY}" looks ({HEAD} head)', xlim=(-0.6, n - 0.4), ylim=(-0.3, 0.2 + 0.125 * max(q, n - 1 - q)))
top.axis("off")

shown = np.ma.masked_where(np.isinf(scores), np.sqrt(weights))   # sqrt makes small weights visible
image = bottom.imshow(shown, cmap="Blues", vmin=0, vmax=1)
image.cmap.set_bad("0.9")
bottom.add_patch(Rectangle((-0.5, q - 0.5), n, 1, fill=False, ec="C1", lw=2.5))
bottom.set_xticks(range(n), words, rotation=60, ha="right", rotation_mode="anchor")
bottom.set_yticks(range(n), words)
bottom.set(title="attention matrix (grey = masked)", xlabel="key", ylabel="query")
bottom.grid(False)

print(f'query          "{QUERY}" (word {q})')
for j in np.argsort(-row)[:3]:
    print(f"attends to     {words[j]:<10} {row[j]:.3f}")
print(f"entropy        {entropy:.2f} bits")
plt.show()
