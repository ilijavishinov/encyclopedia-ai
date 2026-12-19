"""Topic segmentation & keyword extraction.

TextTiling: compare the words before and after every gap between two sentences and cut in the
deep valleys. Then label each piece by TF-IDF, TextRank and RAKE.
"""
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TEXT = "news programme"     # news programme, article about bees
WINDOW = 3                  # sentences compared on each side of a gap, 1 to 8
STRICTNESS = 0.5            # cut where depth > mean + STRICTNESS * standard deviation
PIECE = 1                   # piece whose keywords are drawn

TEXTS = {                   # true part: its sentences
    "news programme": {
        "football": """
        The football team of Tarm won the cup final on Sunday. The team scored the winning goal two
        minutes before the end. Coach Hilda Brook praised the young goal keeper. Thousands of fans
        celebrated the cup in the streets. The coach will leave the team after the season.""",
        "weather": """
        A heavy storm is moving towards the west coast. The storm brings strong wind and up to 80
        millimetres of rain. Schools on the coast will stay closed on Tuesday. Wind and rain should
        become weaker on Wednesday night. The weather service warns of flooded roads near the coast.""",
        "parliament": """
        In parliament the new tax law passed the first vote. The law lowers the income tax for families
        with children. The opposition voted against the law because of the debt. The finance minister
        defended the tax cut for families. A second vote in parliament follows next month.""",
        "space": """
        A small space probe has reached the orbit of Venus. The probe carries a radar that can see
        through the clouds. Engineers received the first radar images this morning. The images show a
        chain of young volcanoes. The probe will stay in orbit around Venus for three years.""",
    },
    "article about bees": {
        "body": """
        A honey bee has two pairs of wings and six legs. The hind legs carry pollen in small baskets.
        Its long tongue reaches the nectar deep inside a flower. Two large eyes help the bee to find
        flowers. The eyes see ultraviolet patterns on the flower.""",
        "hive": """
        In the hive a single queen lays all the eggs. The queen can lay two thousand eggs a day. Young
        worker bees clean the hive and feed the larvae. Older worker bees guard the entrance of the
        hive. In winter the workers keep the queen warm.""",
        "honey trade": """
        Beekeepers harvest honey in early summer. A good year gives about thirty kilograms of honey for
        each colony. The price of honey rose sharply after the war. Cheap honey mixed with sugar syrup
        floods the market. Beekeepers demand stricter tests for the honey on the market.""",
        "decline": """
        Many wild bee species have become rare. Scientists blame pesticides and the loss of meadows.
        Some pesticides damage the memory of the bees. A parasite, the varroa mite, weakens whole
        colonies. Scientists ask farmers to leave meadows and to use fewer pesticides.""",
    },
}
STOP = set("""a an the of in on at to and or for with from by is are was were be been has have had will would can cannot
must should that this these those it its their his her she he they them who which so than as more most only
about into up down out no not all some many each few fewer new two six three after before because against
towards near around through inside""".split())


def stem(word):
    w = word.lower()
    if len(w) < 4 or w == "species":
        return w
    return re.sub("([^us])s$", r"\1", re.sub("(ch|sh|x)es$", r"\1", re.sub("ies$", "y", w)))


def content(sentence): return [stem(w) for w in re.findall("[A-Za-z0-9]+", sentence) if w.lower() not in STOP]


def cosine(a, b):
    a, b = Counter(a), Counter(b)
    size = np.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))
    return sum(a[w] * b[w] for w in a) / size if size else 0


def text_tiling(words):
    """Similarity across each gap, depth of each valley, and the gaps where the text is cut."""
    n = len(words)
    similar = np.array([cosine(sum(words[max(0, g - WINDOW):g], []), sum(words[g:g + WINDOW], [])) for g in range(1, n)])
    depth = []
    for g, value in enumerate(similar):
        left = right = g
        while left > 0 and similar[left - 1] >= similar[left]:              # climb to the next peak on each side
            left -= 1
        while right < n - 2 and similar[right + 1] >= similar[right]:
            right += 1
        depth.append(similar[left] + similar[right] - 2 * value)
    level = np.mean(depth) + STRICTNESS * np.std(depth)
    padded = [0, *depth, 0]
    cuts = [g for g in range(1, n) if padded[g] > max(level, 1e-9) and padded[g - 1] <= padded[g] > padded[g + 1]]
    return similar, np.array(depth), level, cuts


def p_k(truth, found):
    """How often do truth and result disagree whether sentences i and i + k belong together?"""
    k = max(1, int(len(truth) / (2 * len(set(truth))) + 0.5))         # half the average true length
    return np.mean([(truth[i] == truth[i + k]) != (found[i] == found[i + k]) for i in range(len(truth) - k)])


# --- three ways to score keywords of piece i --------------------------------
def tf_idf(pieces, i):
    bags = [Counter(w for s in p for w in content(s)) for p in pieces]
    rare = {w: np.log((1 + len(bags)) / sum(w in b for b in bags)) for w in bags[i]}
    return {w: f / bags[i].total() * rare[w] for w, f in bags[i].items()}


def text_rank(pieces, i):
    """PageRank on the network of words that stand at most two content words apart."""
    nodes = sorted({w for s in pieces[i] for w in content(s)})
    A = np.zeros((len(nodes), len(nodes)))
    for s in pieces[i]:
        c = [nodes.index(w) for w in content(s)]
        for step in (1, 2):
            for a, b in zip(c, c[step:]):
                if a != b:
                    A[a, b] += 1
                    A[b, a] += 1
    flow, p = A / np.maximum(A.sum(1, keepdims=True), 1), np.full(len(nodes), 1 / len(nodes))
    for _ in range(50):
        p = 0.15 / len(nodes) + 0.85 * flow.T @ p
    return dict(zip(nodes, p))


def rake(pieces, i):
    """Phrases between stop words; a word scores its average phrase length."""
    phrases = [[]]
    for w in re.findall("[A-Za-z0-9]+|[,.]", " ".join(pieces[i])):
        if w in ",." or w.lower() in STOP:
            phrases.append([])
        else:
            phrases[-1].append(w.lower())
    phrases = [p for p in phrases if p]
    frequency = Counter(w for p in phrases for w in p)
    degree = Counter()
    for p in phrases:
        degree.update({w: len(p) * p.count(w) for w in set(p)})
    return {" ".join(p): sum(degree[w] / frequency[w] for w in p) for p in phrases}


# --- compute ------------------------------------------------------------
parts = {name: re.findall(r"[^.]+\.", " ".join(body.split())) for name, body in TEXTS[TEXT].items()}
sentences = [s.strip() for p in parts.values() for s in p]
truth = [k for k, p in enumerate(parts.values()) for _ in p]
n = len(sentences)
similar, depth, level, cuts = text_tiling([content(s) for s in sentences])
found = [sum(c <= i for c in cuts) for i in range(n)]
pieces = [[s for s, f in zip(sentences, found) if f == k] for k in range(len(cuts) + 1)]
real = [i for i in range(1, n) if truth[i] != truth[i - 1]]
methods = {"TF-IDF": tf_idf, "TextRank": text_rank, "RAKE": rake}


def best(method, i, count=5): return sorted(methods[method](pieces, i).items(), key=lambda x: -x[1])[:count]


# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["tile"] * 3, list(methods)], figsize=(11, 6.5), layout="constrained")
gaps = np.arange(1, n)
ax["tile"].bar(gaps, depth, 0.55, color=["0.45" if g in cuts else "0.85" for g in gaps], label="depth of the valley")
ax["tile"].plot(gaps, similar, "C7", lw=2.5, label="similarity across the gap")
ax["tile"].axhline(level, color="0.4", ls="--", label="threshold")
for c in cuts:
    ax["tile"].axvline(c, color="k")
low = -0.07 * max(depth.max(), similar.max())
for k, name in enumerate(parts):
    inside = [i for i in range(n) if truth[i] == k]
    ax["tile"].barh(low, len(inside), -low, left=inside[0], color=f"C{k}")
    ax["tile"].text(np.mean(inside) + 0.5, low, name, ha="center", va="center", color="white", weight="bold")
ax["tile"].set(title=f"{TEXT}: coloured stripe = true parts, black lines = cuts", xlabel="sentence", xlim=(0, n))
ax["tile"].legend()
piece = min(PIECE, len(pieces)) - 1
for method in methods:
    names, values = zip(*best(method, piece))
    ax[method].barh(names, values, color="C5")
    ax[method].invert_yaxis()
    ax[method].set(title=f"piece {piece + 1}: {method}", xticks=[])

hits = len(set(cuts) & set(real))
print(f"true changes found {hits} of {len(real)}, wrong cuts {len(cuts) - hits}, P_k {p_k(truth, found):.2f}")
for k in range(len(pieces)):
    print(f"piece {k + 1}: " + " | ".join(", ".join(w for w, _ in best(m, k, 3)) for m in methods))
plt.show()
