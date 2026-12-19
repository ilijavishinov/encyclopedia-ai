"""Diffusion language model: filling in a masked sentence, several tokens at a time.

The "model" is exact: it knows a corpus of 24 short sentences and predicts every
masked word from all sentences that agree with the visible words. The only error
left is that words filled in during the same step are sampled independently.
"""
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
STEPS = 3              # denoising steps T, 1 (everything at once) to 8 (one token per step)
ORDER = "confident"    # confident (most confident first), random, left-to-right
SAMPLES = 1000         # sentences generated for every point of the curves
SEED = 5

CITIES = [("paris", "france", "french"), ("rome", "italy", "italian"), ("tokyo", "japan", "japanese"),
          ("madrid", "spain", "spanish"), ("berlin", "germany", "german"), ("lima", "peru", "spanish")]
ANIMALS = [("dog", "barks"), ("cat", "meows"), ("cow", "moos"), ("owl", "hoots")]
CORPUS = [f"in {city} , {country} , people speak {language}" for city, country, language in CITIES]
CORPUS += [f"{city} is the capital of {country} today ." for city, country, _ in CITIES]
CORPUS += [f"the {a} {x} and the {b} {y} ." for a, x in ANIMALS for b, y in ANIMALS if a != b]
CORPUS = [tuple(sentence.split()) for sentence in CORPUS]
LENGTH, MASK = 8, "[M]"


@lru_cache(None)
def predict(sentence):
    """For every position: the possible words and their probabilities, given the visible words."""
    agree = [s for s in CORPUS if all(seen in (MASK, word) for seen, word in zip(sentence, s))]
    if not agree:      # contradictory words are visible: the model has no idea
        return [(["?"], np.ones(1))] * LENGTH
    result = []
    for words in zip(*agree):
        options = list(dict.fromkeys(words))
        result.append((options, np.array([words.count(w) for w in options]) / len(words)))
    return result


def generate(steps, order, rng):
    """Start fully masked; in each step fill about LENGTH / steps positions. Returns all the stages."""
    stages = [(MASK,) * LENGTH]
    for t in range(steps):
        sentence = list(stages[-1])
        prediction = predict(stages[-1])
        masked = [i for i in range(LENGTH) if sentence[i] == MASK]
        if order == "random":
            masked = rng.permutation(masked)
        elif order == "confident":      # the largest top probability first
            masked.sort(key=lambda i: -prediction[i][1].max())
        how_many = (t + 1) * LENGTH // steps - t * LENGTH // steps
        for i in masked[:how_many]:     # sampled independently of each other: the source of all errors
            words, p = prediction[i]
            sentence[i] = words[np.searchsorted(p.cumsum(), rng.random() * p.sum())]
        stages.append(tuple(sentence))
    return stages


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
stages = generate(STEPS, ORDER, rng)
orders = {"confident": "C0", "random": "C3", "left-to-right": "C2"}
all_steps = range(1, LENGTH + 1)
valid = {order: [np.mean([generate(t, order, rng)[-1] in CORPUS for _ in range(SAMPLES)]) for t in all_steps]
         for order in orders}

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
for row, stage in enumerate(stages):
    for i, word in enumerate(stage):
        new = word != MASK and stages[row - 1][i] == MASK
        color, alpha = ("0.85", 1) if word == MASK else ("C0", 0.95 if new else 0.3)
        top.add_patch(plt.Rectangle((i + 0.04, row + 0.1), 0.92, 0.8, color=color, alpha=alpha, lw=0))
        top.text(i + 0.5, row + 0.5, word, ha="center", va="center", fontsize=9.5,
                 color="white" if new else "k", weight="bold" if new else "normal")
verdict = "a sentence of the corpus" if stages[-1] in CORPUS else "NOT a sentence of the corpus"
top.set(title=f"one generation, {STEPS} step(s), order: {ORDER}. Result: {verdict}", xlim=(0, LENGTH),
        ylim=(len(stages), 0), xticks=[], yticks=np.arange(len(stages)) + 0.5,
        yticklabels=["start"] + [f"step {t + 1}" for t in range(STEPS)])
top.grid(False)

for order, color in orders.items():
    bottom.plot(all_steps, valid[order], "o-", color=color, lw=3 if order == ORDER else 1.5, label=order)
bottom.axvline(STEPS, color="k", lw=1, ls="--")
bottom.set(title="how often the result is a valid sentence",
           xlabel="denoising steps T (8 = one token per step)", ylabel="valid sentences", ylim=(-0.03, 1.03))
bottom.yaxis.set_major_formatter("{x:.0%}")
bottom.legend(loc="lower right")

print(f"corpus           {len(CORPUS)} sentences of {LENGTH} tokens")
print(f"tokens per step  {LENGTH / STEPS:.2f}")
print(f"generated        {' '.join(stages[-1])}")
print("valid sentences  " + "".join(f"{f'T={t}':>6}" for t in all_steps))
for order in orders:
    print(f"  {order:<14} " + "".join(f"{v:6.0%}" for v in valid[order]))
plt.show()
