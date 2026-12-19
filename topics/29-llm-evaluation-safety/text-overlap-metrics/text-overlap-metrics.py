"""Text-overlap metrics: BLEU, ROUGE, chrF and METEOR from scratch.

Scores five candidate sentences against a reference and shows which words each metric
can match, so you can see what the metrics reward and what they miss.
"""
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EXAMPLE = "paraphrase"  # any key of CANDIDATES (add your own sentence there)
BOTH_REFERENCES = False  # also accept the wording of the second reference
MAX_N = 4               # BLEU: longest n-gram (1-4)

REFERENCES = ["the committee approved the new budget on tuesday after a long debate",
              "after a lengthy discussion , the panel passed the new budget on tuesday"]
CANDIDATES = {
    "near-copy": "the committee approved the new budget on tuesday after a lengthy debate",
    "paraphrase": "after hours of discussion , the panel passed the new spending plan on tuesday",
    "word salad": "debate long a after tuesday on budget new the approved committee the",
    "negation": "the committee rejected the new budget on tuesday after a long debate",
    "too short": "the committee approved the budget",
}
SYNONYMS = [{"long", "lengthy"}, {"debate", "discussion"}, {"committee", "panel"}, {"approved", "passed"}]


def words(text):
    return re.findall(r"[a-z0-9']+|[^\sa-z0-9]", text.lower())


def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def f_score(precision, recall, beta=1):
    return (1 + beta**2) * precision * recall / (beta**2 * precision + recall) if precision + recall else 0


def bleu(cand, refs, max_n):
    """Returns the score, the n-gram precisions and the brevity penalty."""
    precisions = []
    for n in range(1, 5):
        counts, ref_counts = ngrams(cand, n), [ngrams(r, n) for r in refs]
        hits = sum(min(c, max(rc[g] for rc in ref_counts)) for g, c in counts.items())   # clipped counts
        smooth = n > 1                      # add one for n > 1, so that one zero does not zero the score
        precisions.append((hits + smooth) / (counts.total() + smooth) if counts else 0)
    closest = min((len(r) for r in refs), key=lambda length: (abs(length - len(cand)), length))
    brevity = min(1, np.exp(1 - closest / len(cand)))
    used = precisions[:max_n]
    return brevity * np.exp(np.mean(np.log(used))) if min(used) > 0 else 0, precisions, brevity


def overlap_pr(a, b, n):
    """Share of a's n-grams found in b (precision) and of b's n-grams found in a (recall)."""
    A, B = ngrams(a, n), ngrams(b, n)
    return (A & B).total() / max(1, A.total()), (A & B).total() / max(1, B.total())


def longest_common_subsequence(a, b):
    """Dynamic programming table, then walk back to list the matched index pairs."""
    D = np.zeros((len(a) + 1, len(b) + 1), int)
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            D[i, j] = D[i - 1, j - 1] + 1 if x == y else max(D[i - 1, j], D[i, j - 1])
    pairs, i, j = [], len(a), len(b)
    while i and j:
        if a[i - 1] == b[j - 1]:
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif D[i - 1, j] >= D[i, j - 1]:
            i -= 1
        else:
            j -= 1
    return pairs


def rouge_l(cand, ref):
    m = len(longest_common_subsequence(cand, ref))
    return f_score(m / len(cand), m / len(ref))


def chrf(cand, ref, beta=2):
    """Precision and recall of character n-grams (no spaces), averaged over n = 1..6."""
    a, b = cand.lower().replace(" ", ""), ref.lower().replace(" ", "")
    pr = np.mean([overlap_pr(a, b, n) for n in range(1, 7) if min(len(a), len(b)) >= n], axis=0)
    return f_score(*pr, beta)


def meteor(cand, ref):
    """Align equal words, then synonyms. Score = recall-weighted F times a penalty for scrambled order."""
    links = {}
    for same in (lambda x, y: x == y, lambda x, y: {x, y} in SYNONYMS):
        for i, w in enumerate(cand):
            free = [j for j, r in enumerate(ref) if j not in links.values() and same(w, r)]
            if i not in links and free:
                links[i] = free[0]
    if not links:
        return 0, {}
    m, P, R = len(links), len(links) / len(cand), len(links) / len(ref)
    chunks = sum(links.get(i - 1, -9) != j - 1 for i, j in links.items())   # runs of neighbouring links
    return 10 * P * R / (R + 9 * P) * (1 - 0.5 * (chunks / m) ** 3), links


def all_scores(text):
    """With several references every metric keeps the best one (BLEU pools them when clipping)."""
    texts = REFERENCES[:1 + BOTH_REFERENCES]
    cand, refs = words(text), [words(r) for r in texts]
    return {f"BLEU-{MAX_N}": bleu(cand, refs, MAX_N)[0],
            "ROUGE-1": max(f_score(*overlap_pr(cand, r, 1)) for r in refs),
            "ROUGE-2": max(f_score(*overlap_pr(cand, r, 2)) for r in refs),
            "ROUGE-L": max(rouge_l(cand, r) for r in refs),
            "chrF": max(chrf(text, r) for r in texts),
            "METEOR": max(meteor(cand, r)[0] for r in refs)}


# --- compute ------------------------------------------------------------
table = {name: all_scores(text) for name, text in CANDIDATES.items()}
metrics = list(table[EXAMPLE])
cand, ref = words(CANDIDATES[EXAMPLE]), words(REFERENCES[0])
_, precisions, brevity = bleu(cand, [words(r) for r in REFERENCES[:1 + BOTH_REFERENCES]], MAX_N)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["words", "words"], ["bars", "table"]], figsize=(11, 7.5), height_ratios=[1, 2],
                             width_ratios=[1, 1.1], layout="constrained")
top, lcs = ax["words"], longest_common_subsequence(cand, ref)
synonym_links = [(i, j) for i, j in meteor(cand, ref)[1].items() if cand[i] != ref[j]]
for links, style, label in [(lcs, "C2-", "longest common subsequence (ROUGE-L)"),
                            (synonym_links, "C6--", "synonym (METEOR)")]:
    for i, j in links:
        top.plot([i, j], [0.85, 0.15], style, label=label if (i, j) == links[0] else None)
for tokens, y, matched in [(cand, 1, {i for i, _ in lcs}), (ref, 0, {j for _, j in lcs})]:
    for i, w in enumerate(tokens):
        box = dict(boxstyle="round", fc="#b5e8dc" if i in matched else "#e8e8e8", ec="none")
        top.text(i, y, w, ha="center", va="center", fontsize=8.5, bbox=box)
top.set(title=f'"{EXAMPLE}" (top) against reference 1 (bottom)',
        xlim=(-0.6, max(len(cand), len(ref)) - 0.4), ylim=(-0.3, 1.75))
top.axis("off")
if lcs or synonym_links:
    top.legend(loc="upper right", ncols=2)

parts = {**{f"{n}-gram precision": p for n, p in enumerate(precisions, 1)}, "brevity penalty": brevity}
rows = {metrics[0]: table[EXAMPLE][metrics[0]], **parts, **{m: table[EXAMPLE][m] for m in metrics[1:]}}
colors = ["C0"] + ["#a8cbf3"] * 5 + ["C1"] * 3 + ["C2", "C6"]
bars = ax["bars"].barh(list(rows), list(rows.values()), color=colors)
ax["bars"].bar_label(bars, fmt="%.3f", padding=3, fontsize=8.5)
ax["bars"].invert_yaxis()
ax["bars"].set(title=f"scores of the {EXAMPLE} (pale = parts of BLEU)", xlim=(0, 1.15), xlabel="score")

values = np.array([[row[m] for m in metrics] for row in table.values()])
ax["table"].imshow(values, vmin=0, vmax=1.2, aspect="auto")
for (i, j), v in np.ndenumerate(values):
    ax["table"].text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.7 else "k")
ax["table"].set(title="all examples", xticks=range(len(metrics)), xticklabels=metrics,
                yticks=range(len(table)), yticklabels=list(table))
ax["table"].grid(False)

print(f"{'':<12}" + "".join(f"{m:>9}" for m in metrics))
for name, row in table.items():
    print(f"{name:<12}" + "".join(f"{v:9.3f}" for v in row.values()))
print(f"\n{EXAMPLE}: n-gram precisions {', '.join(f'{p:.3f}' for p in precisions)}; brevity penalty {brevity:.3f}")
plt.show()
