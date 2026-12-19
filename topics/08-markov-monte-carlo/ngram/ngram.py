"""n-gram language models.

Counts which character follows each short context in a small text, then writes
new text by sampling from those counts, one character at a time.
"""
import textwrap
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ORDER = 4          # n: the context is the last n - 1 characters
TEMPERATURE = 1.0  # below 1: safer choices, above 1: wilder ones
ALPHA = 0.0        # add-alpha smoothing: pretend every character was seen alpha times more
LENGTH = 300       # characters to generate
SEED = 18

CORPUS = """
the model reads the data and the data shapes the model. a good model is a simple story that explains the
data well. we start with a guess, we measure the error, and we change the guess to make the error smaller.
this is learning. the error is the gap between what the model predicts and what the world shows us. when the
model is too simple it cannot follow the data, and when the model is too complex it follows the noise in the
data. the art of learning is to find the model that is just complex enough. probability gives us a language
for uncertainty. a random variable is a number we do not know yet. a distribution tells us which values are
likely and which are rare. the mean is the center of the distribution and the variance is its spread. if we
average many random numbers the average becomes stable, and the shape of its errors becomes the bell curve.
this is the law of large numbers and the central limit theorem. a markov chain is a random walk where the
next step depends only on the present state. the chain forgets its past, yet over time it settles into a
stable distribution. language can be seen as a chain of letters, where each letter depends on the letters
before it. if we count which letters follow which, we can generate new text that looks like the old text.
with a short memory the text is nonsense, with a longer memory it starts to make words, and with a very long
memory it simply repeats what it has read. a neural network learns a smooth map from inputs to outputs. it
is made of layers, and each layer is a linear map followed by a bend. the network learns by gradient
descent, which follows the slope of the error downhill. attention lets every word look at every other word
and decide what matters. the transformer stacks many layers of attention, and it predicts the next word
again and again until the story is done.
"""


def train(text, n):
    """counts[context][c] = how often character c followed this context, for contexts of n - 1 characters."""
    counts = defaultdict(Counter)
    for i in range(n - 1, len(text)):
        counts[text[i - n + 1:i]][text[i]] += 1
    return counts


def train_all(text, n):
    """One table per context length, from 0 to n - 1 characters."""
    return [train(text, j) for j in range(1, n + 1)]


def next_probabilities(tables, context):
    """Smoothed relative frequencies of the next character, then temperature."""
    while context not in tables[len(context)]:   # never seen: back off, drop the oldest character
        context = context[1:]
    seen = np.array([tables[len(context)][context][c] for c in vocabulary], dtype=float)
    p = (seen + ALPHA) / (seen.sum() + ALPHA * len(vocabulary))
    p = p ** (1 / TEMPERATURE)
    return p / p.sum()


def generate(tables, n, length):
    start = rng.integers(len(text) - n)
    out = text[start:start + n - 1]   # begin with a context from the corpus
    for _ in range(length):
        context = out[len(out) - n + 1:]
        out += rng.choice(vocabulary, p=next_probabilities(tables, context))
    return out


def share_deterministic(counts):
    """Contexts with a single known continuation: there the model can only copy."""
    return np.mean([len(c) == 1 for c in counts.values()])


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
text = " ".join(CORPUS.lower().split())
vocabulary = sorted(set(text))
tables = train_all(text, ORDER)
counts = tables[-1]
generated = generate(tables, ORDER, LENGTH)
context = generated[len(generated) - ORDER + 1:]
p = next_probabilities(tables, context)

orders = np.arange(1, 11)
models = [train(text, n) for n in orders]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["next", "next"], ["contexts", "copying"]], figsize=(9, 6),
                             layout="constrained")
top = [i for i in np.argsort(-p, kind="stable")[:16] if p[i] > 0]
ax["next"].bar(range(len(top)), p[top], 0.8)
names = [vocabulary[i].replace(" ", "␣") for i in top]
ax["next"].set_xticks(range(len(top)), names, fontsize=12, weight="bold")
shown = context.replace(" ", "␣") or "(no context)"
ax["next"].set(title=f"most likely characters after “{shown}”", ylabel="P(next)", xlim=(-0.6, 15.6))
ax["contexts"].plot(orders, [len(m) for m in models], "o-")
ax["contexts"].set(title="different contexts seen", xlabel="order n", xticks=orders, ylim=(0, None))
ax["copying"].plot(orders, [100 * share_deterministic(m) for m in models], "o-", color="C1")
ax["copying"].set(title="contexts with only one known continuation (%)", xlabel="order n",
                  xticks=orders, ylim=(0, 105))
for key in ("contexts", "copying"):
    ax[key].axvline(ORDER, color="k", ls=":", lw=1)

print(f"contexts seen            {len(counts)}")
print(f"deterministic contexts   {share_deterministic(counts):.1%}")
print(f"vocabulary |V|           {len(vocabulary)}")
print(f"corpus characters        {len(text)}")
for n in sorted({1, 2, ORDER, 8}):
    sample = generated if n == ORDER else generate(train_all(text, n), n, 120)
    print(f"\nn = {n}:\n" + textwrap.fill(sample, 90))
plt.show()
