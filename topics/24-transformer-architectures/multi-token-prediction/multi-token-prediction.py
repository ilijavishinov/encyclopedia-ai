"""Multi-token prediction (MTP): guess several tokens, verify them in one pass.

Trains one predictor per distance on a toy language by counting, then decodes with
self-speculation: the far heads draft tokens and the next-token head checks them.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
HEADS = 4           # k: tokens predicted per position, 1 to 6
RANDOMNESS = 0.08   # probability that a word of the text is replaced by a random word
PASSES = 14         # forward passes shown in the table
SEED = 3
MAX_HEADS = 6

VOCABULARY = "the cat dog sat ran on under a mat rug and then slept ate . it".split()
TEMPLATES = ["the * sat on the mat .", "a * ran under a rug .", "then it slept .",
             "the * ate and then it slept ."]    # * = cat or dog
V = len(VOCABULARY)
FULL_STOP = VOCABULARY.index(".")
rng = np.random.default_rng(SEED)


def corpus(n):
    """Random template sentences, as a list of word numbers."""
    text = []
    while len(text) < n:
        for word in rng.choice(TEMPLATES).split():
            if word == "*":
                word = rng.choice(["cat", "dog"])
            elif rng.random() < RANDOMNESS:
                word = rng.choice(VOCABULARY)
            text.append(VOCABULARY.index(word))
    return np.array(text)


def train(text):
    """counts[i, a, b, c] = how often c came i + 1 words after the pair (a, b).

    This table stands in for a trained network: head i + 1 sees the last two words and predicts i + 1 ahead.
    """
    counts = np.zeros((MAX_HEADS, V, V, V))
    for i in range(MAX_HEADS):
        n = len(text) - i - 2
        np.add.at(counts[i], (text[:n], text[1:n + 1], text[i + 2:]), 1)
    counts[..., FULL_STOP] += 1e-9               # unseen pairs predict a full stop
    return counts


def accuracy(i, text):
    n = len(text) - i - 2
    return np.mean(best[i][text[:n], text[1:n + 1]] == text[i + 2:])


def sample(a, b):
    """The main model (head 1) draws the next word after (a, b)."""
    p = counts[0, a, b]
    return rng.choice(V, p=p / p.sum())


def decode(k, passes):
    """Self-speculative decoding. Returns for every pass the accepted words and the rejected draft."""
    text = [VOCABULARY.index("the"), VOCABULARY.index("cat")]
    verified, rows = sample(*text), []
    for _ in range(passes):
        draft = [best[i][text[-2], text[-1]] for i in range(1, k)]      # heads 2..k guess ahead
        accepted, rejected, context = [verified], None, [text[-1], verified]
        for guess in draft:
            token = sample(*context[-2:])        # what the main model says at this position
            if token != guess:                   # first mismatch: keep the main model's word instead
                rejected = guess
                break
            accepted.append(token)
            context.append(token)
        else:
            token = sample(*context[-2:])        # every draft was right: one bonus word
        verified = token                         # it starts the next pass
        text += accepted
        rows.append((accepted, rejected))
    return rows


def statistics(rows, k):
    """Mean tokens per pass, and for every draft how often it is right when those before it were."""
    lengths = np.array([len(accepted) for accepted, _ in rows])
    rates = [np.mean(lengths[lengths > i] > i + 1) if (lengths > i).any() else 0 for i in range(k - 1)]
    return lengths.mean(), rates


# --- train and decode ---------------------------------------------------
counts = train(corpus(6000))
best = counts.argmax(-1)                         # most likely word for every head and pair
test = corpus(1200)
accuracies = [accuracy(i, test) for i in range(MAX_HEADS)]
rows = decode(HEADS, PASSES)
long_run = [statistics(decode(k, 800), k) for k in range(1, MAX_HEADS + 1)]
tokens_per_pass, rates = long_run[HEADS - 1]
formula = 1 + np.cumprod(rates).sum()            # 1 + a2 + a2 a3 + a2 a3 a4 + ...

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["accuracy", "speed"], ["table", "table"]], figsize=(9, 8.5),
                             height_ratios=[1, 2], layout="constrained")
k = np.arange(1, MAX_HEADS + 1)
bars = ax["accuracy"].bar(k, accuracies, 0.6, color=["C0" if i <= HEADS else "0.85" for i in k])
ax["accuracy"].bar_label(bars, [f"{a:.0%}" for a in accuracies])
ax["accuracy"].set(title="accuracy on new text (grey: head not used)", xlabel="head (words ahead)",
                   ylim=(0, 1))
ax["speed"].plot(k, [tokens for tokens, _ in long_run], "C0o-")
ax["speed"].plot(HEADS, tokens_per_pass, "C1o", ms=10, label="your k")
ax["speed"].axhline(1, color="0.6", ls="--", label="no drafts")
ax["speed"].set(title="tokens per forward pass (800 passes)", xlabel="heads k", ylim=(0, None))
ax["speed"].legend(loc="lower right")

table = ax["table"]
for r, (accepted, rejected) in enumerate(rows):
    table.text(-0.52, r, f"pass {r + 1}", va="center", ha="right", color="0.4", fontsize=9)
    cells = [(VOCABULARY[w], "C0" if i == 0 else "C5") for i, w in enumerate(accepted)]
    if rejected is not None:
        cells.append(("✗ " + VOCABULARY[rejected], "C1"))
    for i, (word, color) in enumerate(cells):
        table.add_patch(plt.Rectangle((i - 0.46, r - 0.4), 0.92, 0.8, color=color, alpha=0.9))
        table.text(i, r, word, ha="center", va="center", color="w", weight="bold", fontsize=9)
table.set(title="blue: verified next word, green: accepted drafts, orange: first rejected draft",
          xlim=(-1, max(HEADS, 3) - 0.5), ylim=(len(rows) - 0.5, -0.5))
table.axis("off")

shown = np.mean([len(accepted) for accepted, _ in rows])
drafts = sum(len(a) - 1 + (r is not None) for a, r in rows)
print("generated             ", " ".join(VOCABULARY[w] for accepted, _ in rows for w in accepted)[-70:])
print(f"tokens per pass        {shown:.2f} in the {PASSES} passes shown, "
      f"{tokens_per_pass:.2f} in the long run")
print(f"draft acceptance rate  {sum(len(a) - 1 for a, _ in rows) / max(drafts, 1):.0%} in the passes shown")
print(f"formula 1 + a2 + a2·a3 + ... = {formula:.2f} with a =", [round(float(a), 2) for a in rates])
plt.show()
