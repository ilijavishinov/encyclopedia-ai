"""Speech recognition metrics: WER, CER, MER and WIL.

Aligns a recognised sentence with what was really said (edit distance), counts the errors,
and shows how much text normalisation changes the score.
"""
import re

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EXAMPLE = "typical"   # any key of EXAMPLES (add your own pair there)
UNITS = "words"       # words, characters (for the table)
NORMALISE = True      # normalise both texts before filling the table

EXAMPLES = {          # name: (what was said, what the recogniser wrote)
    "typical": ("the quick brown fox jumps over the lazy dog", "the quick brown fox jumped over a lazy dog"),
    "normalisation": ("Dr. Smith said the rate rose 20% in 2024.",
                      "doctor smith said the rate rose twenty percent in twenty twenty four"),
    "short command": ("call mom", "call tom"),
    "insertions": ("yes", "yes yes I said yes"),
    "noisy audio": ("please send the quarterly report to the finance team by friday",
                    "please send report to finance friday"),
}
ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
SHORT_FORMS = {"dr": "doctor", "mr": "mister", "mrs": "missus", "st": "saint", "vs": "versus", "&": "and"}


def number_words(digits):
    n = int(digits)
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + (" " + ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return ONES[n // 100] + " hundred" + (" " + number_words(n % 100) if n % 100 else "")
    if 1100 <= n < 2100 and n % 100 >= 10:            # read as a year: twenty twenty four
        return number_words(n // 100) + " " + number_words(n % 100)
    return digits


def normalise(text):
    """Lower case, numbers and % spelled out, no punctuation, abbreviations expanded."""
    text = re.sub(r"\d+", lambda m: f" {number_words(m[0])} ", text.lower().replace("%", " percent"))
    text = re.sub(r"[^\w'&\s]|_", " ", text)
    return " ".join(SHORT_FORMS.get(w, w) for w in text.split())


def align(ref, hyp):
    """Edit-distance table, the cheapest path through it, and the list of operations on that path."""
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0], D[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1,                                  # deletion
                          D[i, j - 1] + 1,                                  # insertion
                          D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))     # match or substitution
    i, j, path, ops = n, m, [(n, m)], []
    while i or j:                                                           # walk back from the last cell
        if i and j and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            i, j = i - 1, j - 1
            ops.append(("hit" if ref[i] == hyp[j] else "substitution", ref[i], hyp[j]))
        elif i and D[i, j] == D[i - 1, j] + 1:
            i -= 1
            ops.append(("deletion", ref[i], "-"))
        else:
            j -= 1
            ops.append(("insertion", "-", hyp[j]))
        path.append((i, j))
    return D, path[::-1], ops[::-1]


def error_rates(ref, hyp):
    """Returns the error rate (WER or CER), MER, WIL and the counts of each operation."""
    ops = [op for op, *_ in align(ref, hyp)[2]]
    count = {k: ops.count(k) for k in ("hit", "substitution", "deletion", "insertion")}
    hits, errors = count["hit"], len(ops) - count["hit"]
    return errors / len(ref), errors / len(ops), 1 - hits**2 / (len(ref) * len(hyp)), count


# --- compute ------------------------------------------------------------
raw = EXAMPLES[EXAMPLE]
clean = [normalise(t) for t in raw]
summary = {}                                                # WER, CER, MER, WIL for raw and normalised text
for name, (said, written) in [("raw text", raw), ("normalised text", clean)]:
    wer, mer, wil, _ = error_rates(said.split(), written.split())
    summary[name] = [wer, error_rates(said, written)[0], mer, wil]

ref, hyp = [t.split() if UNITS == "words" else list(t) for t in (clean if NORMALISE else raw)]
D, path, ops = align(ref, hyp)
rate, mer, wil, count = error_rates(ref, hyp)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.8), width_ratios=[1.5, 1], layout="constrained")
left.imshow(D, cmap="Blues", vmax=1.3 * max(1, D.max()), aspect="auto")
path_rows, path_cols = zip(*path)
left.plot(path_cols, path_rows, color="C1", lw=14 if UNITS == "words" else 5, alpha=0.45, solid_capstyle="round")
if D.size < 600:
    for (i, j), v in np.ndenumerate(D):
        left.text(j, i, v, ha="center", va="center", fontsize=9 if D.size < 250 else 6)
left.set_xticks(range(len(hyp) + 1), ["", *hyp], rotation=50 if UNITS == "words" else 0,
                ha="left" if UNITS == "words" else "center")
left.set_yticks(range(len(ref) + 1), ["", *ref])
left.xaxis.tick_top()
left.set(title=f"edit distance table (orange: the cheapest path, {D[-1, -1]} edits)",
         xlabel="what the recogniser wrote", ylabel="what was said")
left.grid(False)

x = np.arange(4)
for shift, (name, values), color in zip([-0.19, 0.19], summary.items(), ["C4", "C0"]):
    bars = right.bar(x + shift, values, 0.36, color=color, label=name)
    right.bar_label(bars, fmt=lambda v: f"{v:.0%}", padding=2, fontsize=9)
right.axhline(1, color="0.6", ls="--", label="100%")
right.set_xticks(x, ["WER", "CER", "MER", "WIL"])
right.set(title="error rates of the sentence", ylabel="error rate",
          ylim=(0, 1.25 * max(1, *map(max, summary.values()))))
right.legend(loc="upper right", ncols=3)

print("alignment   " + "  ".join(a if op == "hit" else f"[{a} > {b}]" for op, a, b in ops))
print(f"{UNITS} in the reference: {len(ref)};  " + ", ".join(f"{k} {v}" for k, v in count.items()))
print(f"{'WER' if UNITS == 'words' else 'CER'} {rate:.1%}   MER {mer:.1%}   WIL {wil:.1%}\n")
print(f"{'':<17}{'WER':>7}{'CER':>7}{'MER':>7}{'WIL':>7}")
for name, values in summary.items():
    print(f"{name:<17}" + "".join(f"{v:7.1%}" for v in values))
plt.show()
