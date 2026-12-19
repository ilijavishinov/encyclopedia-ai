"""BPE tokenization: learning which characters to glue together.

Learns byte-pair merges from a small training text, then applies them to the
training text and to a test sentence with words it has never seen.
"""
from collections import Counter

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# --- knobs (same as on the page) ---------------------------------------
TRAIN = ("the lowest newer wider low lower newest widest the low slow slower slowest "
         "new news newer the lower lowest wide wider widest")
TEST = "the newest slowness is unlowered"
MERGES = 8         # merges applied when tokenizing, 0 to 40
MAX_MERGES = 40    # merges learned for the curve


def split_words(text):
    """One string per word; "▁" marks where a word starts, so no spaces are needed later."""
    return ["▁" + w for w in text.lower().split()]


def apply_merge(symbols, a, b):
    """Glue every neighbouring (a, b) in a list of symbols, from left to right."""
    out, i = [], 0
    while i < len(symbols):
        if symbols[i:i + 2] == [a, b]:
            out.append(a + b)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


def learn_bpe(text, max_merges):
    """Repeatedly merge the most frequent neighbouring pair. Returns the merges and the token counts."""
    word_counts = Counter(split_words(text))
    spelled = {w: list(w) for w in word_counts}     # every word starts as single characters
    count_tokens = lambda: sum(len(spelled[w]) * c for w, c in word_counts.items())
    merges, curve = [], [count_tokens()]
    for _ in range(max_merges):
        pairs = Counter()
        for w, c in word_counts.items():
            for pair in zip(spelled[w], spelled[w][1:]):
                pairs[pair] += c                    # a word seen c times counts c times
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))   # most frequent; ties: alphabetical order
        if pairs[best] < 2:
            break                                   # gluing a pair seen once does not generalise
        merges.append((*best, pairs[best]))
        spelled = {w: apply_merge(s, *best) for w, s in spelled.items()}
        curve.append(count_tokens())
    return merges, curve


def tokenize(text, merges):
    """New text: start from characters and replay the merges in the order they were learned."""
    result = []
    for word in split_words(text):
        symbols = list(word)
        for a, b, _ in merges:
            symbols = apply_merge(symbols, a, b)
        result.append(symbols)
    return result


# --- compute ------------------------------------------------------------
merges, curve = learn_bpe(TRAIN, MAX_MERGES)
used = merges[:MERGES]
train_tokens, test_tokens = tokenize(TRAIN, used), tokenize(TEST, used)
characters = set("".join(split_words(TRAIN)))
n_letters = len("".join(TRAIN.split()))
n_train, n_test = (sum(map(len, t)) for t in (train_tokens, test_tokens))

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(9, 8), layout="constrained")
text_fig, plot_fig = fig.subfigures(2, 1, height_ratios=[1, 1.5])
token_color = {}     # the same token gets the same colour everywhere


def draw_tokens(ax, words, title, width=62):
    """Write the tokens in rows of fixed-width letters, one coloured box per token."""
    x = y = 0
    for word in words:
        if x + sum(map(len, word)) > width:
            x, y = 0, y + 1
        for token in word:
            color = token_color.setdefault(token, f"C{len(token_color) % 8}")
            ax.add_patch(FancyBboxPatch((x + 0.12, y - 0.3), len(token) - 0.24, 0.6, fc=color, alpha=0.3,
                                        lw=0, boxstyle="round,pad=0.05,rounding_size=0.15"))
            for i, letter in enumerate(token):
                ax.text(x + i + 0.5, y, letter, ha="center", va="center", family="monospace", fontsize=10.5)
            x += len(token)
        x += 1.2
    ax.set(xlim=(0, width), ylim=(y + 0.6, -0.6))
    ax.set_title(title, loc="left")
    ax.axis("off")


top, bottom = text_fig.subplots(2, 1, height_ratios=[3, 1])
draw_tokens(top, train_tokens, f"training text after {len(used)} merges: {n_train} tokens (box = token)")
draw_tokens(bottom, test_tokens, f"test text: {n_test} tokens")

left, right = plot_fig.subplots(1, 2, width_ratios=[1, 1.2])
shown = merges[:16]
rows = range(len(shown))
left.barh(rows, [count for _, _, count in shown], color=["C0" if i < MERGES else "0.8" for i in rows])
left.set_yticks(rows, [f"{i}. {a} + {b}" for i, (a, b, _) in enumerate(shown, 1)], family="monospace")
left.set(title="first merges learned (blue = in use)", xlabel="times the pair occurred")
left.set_ylim(max(len(shown), 1) - 0.4, -0.6)
left.grid(axis="y", visible=False)
right.plot(curve, "C0")
right.plot(len(used), curve[len(used)], "o", color="C1", ms=8, label=f"{len(used)} merges")
right.set(title="training tokens", xlabel="number of merges", ylim=(0, curve[0] * 1.05))
right.legend()

print("merges              " + ", ".join(f"{a}+{b} ({n}x)" for a, b, n in used))
print(f"vocabulary size     {len(characters) + len(used)} = {len(characters)} letters + {len(used)} merges")
print(f"training tokens     {n_train}  ({curve[0]} without merges)")
print(f"characters / token  {n_letters / n_train:.2f}")
print(f"test tokens         {n_test}: " + " ".join("|".join(w) for w in test_tokens))
plt.show()
