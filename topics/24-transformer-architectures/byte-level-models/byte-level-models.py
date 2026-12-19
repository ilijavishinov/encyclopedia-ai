"""Byte-level models: cut raw text into patches where the next byte is hard to predict.

A tiny byte model (counts of which byte follows which context, smoothed) reads a short story. Its entropy
at every position of a new text decides where a patch starts, as in the Byte Latent Transformer. A
byte-pair-encoding tokenizer learned from the same story serves as comparison, with and without typos.
"""
from collections import Counter, defaultdict
import numpy as np
import matplotlib.pyplot as plt

THRESHOLD = 2.0       # try 1.0 or 3.0: a new patch starts where the entropy exceeds this many bits
CONTEXT = 6           # try 0 or 2: how many previous bytes the byte model may look at
MERGES = 250          # merges of the BPE tokenizer
TYPOS = 6             # neighbouring letters swapped in the damaged text
TEXT = "Last winter Marguerite Delacroix climbed the stairs and the light went out over the harbour. " \
       "Nobody knew that whales whistle."
SEED = 0

STORY = """\
The old lighthouse stood at the end of the harbour. The keeper of the lighthouse was called Marguerite
Delacroix. Every evening Marguerite Delacroix climbed the stairs and lit the lamp. The lamp turned slowly
and the light went out over the water. The fishermen knew the light and the light brought them home. In
the morning the wind was cold and the water was grey. Marguerite walked along the harbour and spoke with
the fishermen. They told her about the weather, about the fish and about the strange ship that had been
seen in the north. "Nobody knows where the ship comes from," said the oldest of the fishermen. "It has no
name and it has no flag." Marguerite Delacroix went back to the lighthouse and wrote everything down in
her book. She wrote the day, the hour, the wind and the name of every ship that passed the harbour. The
book was older than the lamp. Her mother had written in the book, and the mother of her mother had written
in the book as well. In the evening the wind became stronger. The rain came over the water and the
fishermen stayed at home. Marguerite climbed the stairs and lit the lamp. Then she saw the ship. It was
coming from the north, and it was coming straight towards the harbour. She turned the light towards the
water and rang the bell of the lighthouse. The people of the harbour heard the bell and came out of their
houses. They carried lamps and ropes. The ship came closer and closer, and then it stopped in front of the
harbour. A small boat came to the shore. There was an old woman in the boat, and she had a book in her
hand. "My name is Marguerite Delacroix," said the old woman, "and I have been looking for this lighthouse
for a very long time." Nobody said anything. The wind became weaker and the rain stopped. Then Marguerite
took the old woman by the hand, and together they climbed the stairs of the lighthouse. In the morning the
ship was gone, but there were two names in the book, and both of them were the same.""".replace("\n", " ")


def count_contexts(data):
    """counts[context][next byte] for all contexts of 0 to CONTEXT bytes."""
    counts = defaultdict(Counter)
    for i, byte in enumerate(data):
        for n in range(min(i, CONTEXT) + 1):
            counts[data[i - n:i]][byte] += 1
    return counts


def predict(counts, data, i):
    """Distribution of byte i (Witten-Bell: long contexts where they were seen, shorter ones otherwise)."""
    p = np.full(256, 1 / 256)
    for n in range(min(i, CONTEXT) + 1):
        seen = counts.get(data[i - n:i])
        if seen is None:
            break
        total, kinds = sum(seen.values()), len(seen)
        p *= kinds / (total + kinds)
        for byte, c in seen.items():
            p[byte] += c / (total + kinds)
    return p


def entropies(counts, text):
    data = text.encode("utf-8")
    ps = [predict(counts, data, i) for i in range(len(data))]
    return np.array([-(p * np.log2(p)).sum() for p in ps])


def merge(word, pair):
    out, i = [], 0
    while i < len(word):
        if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
            out.append(word[i] + word[i + 1])
            i += 2
        else:
            out.append(word[i])
            i += 1
    return out


def split_words(text):
    return [[bytes([b]) for b in w.encode("utf-8")] for w in text.replace(" ", "\0 ").split("\0")]


def learn_bpe(text):
    words, merges = split_words(text), []
    for _ in range(MERGES):
        pairs = Counter((a, b) for w in words for a, b in zip(w, w[1:]))
        pair, n = pairs.most_common(1)[0]
        if n < 2:
            break
        merges.append(pair)
        words = [merge(w, pair) for w in words]
    return merges


def count_tokens(text, merges):
    words = split_words(text)
    for pair in merges:
        words = [merge(w, pair) for w in words]
    return sum(map(len, words))


def add_typos(text, rng):
    chars = list(text)
    inner = [i for i in range(1, len(chars) - 2) if "".join(chars[i - 1:i + 3]).isalpha()]
    for i in rng.choice(inner, TYPOS, replace=False):
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    return "".join(chars)


counts, merges = count_contexts(STORY.encode("utf-8")), learn_bpe(STORY)
damaged = add_typos(TEXT, np.random.default_rng(SEED))
results = {}
print("text        bytes  BPE tokens  entropy patches  words  mean entropy")
for name, text in (("original", TEXT), ("typos", damaged)):
    h = entropies(counts, text)
    start = (h > THRESHOLD) | (np.arange(len(h)) == 0)
    results[name] = (text, h, start)
    tokens, words = count_tokens(text, merges), len(text.split())
    print(f"{name:10}{len(h):7}{tokens:12}{start.sum():17}{words:7}{h.mean():14.2f}")
cuts = np.append(np.flatnonzero(results["original"][2]), len(TEXT.encode()))
print("patches:", "|".join(TEXT.encode()[a:b].decode(errors="replace") for a, b in zip(cuts, cuts[1:])))

fig, ax = plt.subplots(2, 1, figsize=(13, 5.4), layout="constrained", sharey=True)
for a, (name, (text, h, start)) in zip(ax, results.items()):
    patch = np.cumsum(start) - 1
    colors = np.array(["C0", "C2", "C1", "C4"])[patch % 4]
    a.bar(range(len(h)), h, color=colors, width=0.8)
    a.axhline(THRESHOLD, color="C3", ls="--", lw=1.2)
    a.set_xticks(range(len(h)), [c if c != " " else "_" for c in text], fontsize=8)
    for label, c in zip(a.get_xticklabels(), colors):
        label.set_color(c)
    a.set(title=f"{name}: {start.sum()} patches (one colour = one patch)", xlim=(-1, len(h)),
          ylabel="entropy before the byte (bits)")
plt.show()
