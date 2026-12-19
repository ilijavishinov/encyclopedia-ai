"""Perplexity and bits-per-byte.

Trains a small n-gram language model on 3 KB of text with characters or BPE tokens,
then measures how surprised it is by other text, per token and per byte.
"""
import re
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MERGES = 0          # tokenizer: 0 = characters, 60 or 300 = BPE with that many merges
CONTEXT = 3         # previous tokens the model looks at, 0-6
SMOOTHING = 1.0     # beta: weight of the shorter context when blending
TEST = "english"    # english (held-out), python (other domain), leaked (part of the training text)

MAX_CONTEXT = 6
TRAIN = " ".join("""
The old lighthouse stood at the end of a narrow spit of rock, and for most of the year its only visitors
were gulls. Every evening the keeper climbed the spiral stairs, trimmed the wick, wound the clockwork that
turned the great lens, and wrote the weather in a thick blue logbook. The entries were short and almost
always the same: wind from the west, sea moderate, visibility good, light lit at dusk. On stormy nights the
entries grew longer. The keeper wrote about the height of the waves, about the ships that passed too close
to the reef, and about the sound the wind made when it found a gap in the window frame. In the spring the
supply boat came once a week. It brought flour, oil for the lamp, letters, and sometimes a newspaper that
was already a month old. The keeper read every page, even the advertisements, and then used the paper to
light the stove. In the summer the boat came twice a week, and the keeper's sister came with it to spend a
few days on the rock. She brought seeds for the small garden behind the house, where the keeper grew
potatoes, onions and a row of stubborn carrots that never grew longer than a finger. The sea changed its
colour with the weather. On calm mornings it was pale green near the rocks and deep blue further out. Before
a storm it turned the colour of slate, and the waves began to break white on the reef long before the wind
arrived. The keeper learned to read these signs the way other people read the clock. When the sea turned
grey and the gulls flew inland, the keeper checked the oil, cleaned the glass of the lens, and filled the
stove with wood for the long night ahead. In the autumn the fog came. Some days it rolled in from the sea so
thick that the keeper could not see the end of the rock from the door of the house. On those days the light
was not enough, and the keeper rang the fog bell every half minute, hour after hour, until the fog lifted or
the morning came. The ships answered with their horns, low and long, and the keeper wrote down each one in
the logbook: a horn to the north, a horn to the west, a small boat with no horn at all, rowing slowly past
the reef. Winter was the hardest season. The supply boat could not land for weeks at a time, and the keeper
lived on dried fish, potatoes and tea. The wind never stopped. It pushed against the walls of the house day
and night, and the keeper learned to sleep through its noise the way a miller sleeps through the sound of
the wheel. Every night the light was lit at dusk and put out at dawn, and every night the keeper climbed the
stairs to wind the clockwork, trim the wick and look out at the dark water. When the keeper finally retired,
the lighthouse was given an electric lamp and a motor to turn the lens. No one lived on the rock after that.
The logbook went to a museum in the town, where it lies open in a glass case. Visitors read the short
entries, wind from the west, sea moderate, visibility good, and wonder what it was like to write the same
words every night for forty years.
""".split())
TESTS = {
    "english": " ".join("""
Many years later the keeper's niece visited the museum. She stood for a long time in front of the glass case
and read the entries from the winter she remembered best, when the supply boat did not come for six weeks
and the wind blew from the north without stopping. The entries were short: wind from the north, sea rough,
visibility poor, light lit at dusk. Beside one of them, in small letters, the keeper had written that the
carrots had frozen in the garden and that the gulls had come to sit on the warm glass of the lamp room.
""".split()),
    "python": '''def moving_average(values, window=3):
    """Return the running mean of a list of numbers."""
    out = []
    for i in range(len(values) - window + 1):
        chunk = values[i:i + window]
        out.append(sum(chunk) / window)
    return out

print(moving_average([4, 8, 15, 16, 23, 42]))''',
    "leaked": TRAIN[1430:2030],
}


# --- tokenizer: byte-pair encoding ----------------------------------------
def split_words(text):
    """Merges never cross a word; a word keeps the space in front of it."""
    return re.findall(r" ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s", text)


def merge_pair(tokens, pair):
    out = []
    for t in tokens:
        if out and (out[-1], t) == pair:
            out[-1] += t
        else:
            out.append(t)
    return out


def learn_merges(text, n_merges):
    """Repeatedly glue the most frequent pair of neighbouring tokens together."""
    words = [(list(w), count) for w, count in Counter(split_words(text)).items()]
    merges = []
    for _ in range(n_merges):
        pairs, best, best_count = Counter(), None, 1
        for tokens, count in words:
            for pair in zip(tokens, tokens[1:]):
                pairs[pair] += count
                if pairs[pair] > best_count:
                    best, best_count = pair, pairs[pair]
        merges.append(best)
        words = [(merge_pair(tokens, best), count) for tokens, count in words]
    return merges


def encode(text, merges):
    words = {w: list(w) for w in set(split_words(text))}
    for pair in merges:                            # apply the merges in the order they were learned
        words = {w: merge_pair(tokens, pair) for w, tokens in words.items()}
    return [t for w in split_words(text) for t in words[w]]


# --- language model: n-gram with smooth back-off --------------------------
def count_ngrams(tokens):
    """counts[context] = how often each token followed this context (contexts of 0-6 tokens)."""
    counts = defaultdict(Counter)
    for t, token in enumerate(tokens):
        for n in range(min(MAX_CONTEXT, t) + 1):
            counts[tuple(tokens[t - n:t])][token] += 1
    return counts


def surprisal(tokens, counts, vocabulary):
    """-log2 p(token | last n tokens) for every n (rows) and position (columns), in bits."""
    bits = np.zeros((MAX_CONTEXT + 1, len(tokens)))
    for t, token in enumerate(tokens):
        p = 1 / vocabulary                         # start from a uniform guess, then refine it
        for n in range(MAX_CONTEXT + 1):
            seen = counts.get(tuple(tokens[t - n:t])) if n <= t else None
            if seen:                               # an unseen context adds nothing: keep the shorter one
                p = (seen[token] + SMOOTHING * p) / (seen.total() + SMOOTHING)
            bits[n, t] = -np.log2(p)
    return bits


# --- train and evaluate ---------------------------------------------------
merges = learn_merges(TRAIN, MERGES)
train, test = encode(TRAIN, merges), encode(TESTS[TEST], merges)
counts, vocabulary = count_ngrams(train), 128 + MERGES
test_bits = surprisal(test, counts, vocabulary)
n_bytes = len(TESTS[TEST].encode())
bpb_train = surprisal(train, counts, vocabulary).sum(axis=1) / len(TRAIN.encode())
bpb_test = test_bits.sum(axis=1) / n_bytes
bits = test_bits[CONTEXT]
cross_entropy = bits.mean()                        # bits per token

# --- draw -----------------------------------------------------------------
fig, (top, ax) = plt.subplots(2, 1, figsize=(9, 7.5), height_ratios=[1.3, 1], layout="constrained")
ROWS, COLUMNS = 12, 52
shade, row, col = np.full((ROWS, COLUMNS), np.nan), 0, 0
for token, b in zip(test, bits):
    for i, char in enumerate(token):
        if row < ROWS:
            shade[row, col] = b
            top.text(col, row, "↵" if char == "\n" else char, ha="center", va="center", fontsize=8.5,
                     family="monospace", color="white" if b > 6.5 else "k")
            if i == 0 and len(token) > 1:          # mark where a multi-character token starts
                top.plot([col - 0.5] * 2, [row - 0.45, row + 0.45], color="k", lw=1)
        row, col = (row + 1, 0) if char == "\n" or col == COLUMNS - 1 else (row, col + 1)
image = top.imshow(shade, cmap="Blues", vmin=0, vmax=12, aspect="auto")
fig.colorbar(image, ax=top, label="surprisal (bits)", pad=0.01)
top.grid(False)
top.set(title=f"how surprising each token of the {TEST} text is (context n = {CONTEXT})",
        xticks=[], yticks=[])
ax.plot(bpb_train, "o-", color="C0", label="training text")
ax.plot(bpb_test, "o-", color="C1", label=f"evaluation text ({TEST})")
ax.plot(CONTEXT, bpb_test[CONTEXT], "o", ms=12, mfc="none", mec="k", label="selected n")
ax.axhline(7, color="0.5", ls=":", label="uniform over 128 characters")
ax.set(title="bits per byte", xlabel="context length n", ylabel="bits per byte", ylim=(0, None))
ax.legend()

print(f"tokens / bytes         {len(test)} / {n_bytes}  ({n_bytes / len(test):.2f} bytes per token)")
print(f"cross-entropy          {cross_entropy:.2f} bits per token")
print(f"perplexity per token   {2 ** cross_entropy:.3f}")
print(f"bits per byte          {bpb_test[CONTEXT]:.3f}  (per-byte perplexity {2 ** bpb_test[CONTEXT]:.3f})")
print("bits per byte, n = 0-6:")
print("  training text       ", *(f"{b:.2f}" for b in bpb_train))
print("  evaluation text     ", *(f"{b:.2f}" for b in bpb_test))
plt.show()
