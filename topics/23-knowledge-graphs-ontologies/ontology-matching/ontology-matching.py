"""Ontology matching: connecting two vocabularies.

Scores every pair of classes by name, thesaurus and position in the hierarchy,
extracts a one-to-one alignment and compares it with the reference.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
NAME_MEASURE = "edit"   # edit, triples, words
ALPHA = 0.5             # weight of the structure, 0 to 0.9
THRESHOLD = 0.25
USE_THESAURUS = True
ONE_TO_ONE = True

# (class, index of its parent)
ONTOLOGY_1 = [("Thing", None), ("Person", 0), ("Author", 1), ("Reviewer", 1), ("Chair", 1), ("Document", 0),
              ("Contribution", 5), ("Full paper", 6), ("Poster", 6), ("Review", 5), ("Event", 0),
              ("Conference", 10), ("Workshop", 10), ("Session", 10), ("Organisation", 0),
              ("Sponsor", 14), ("Publisher", 14)]
ONTOLOGY_2 = [("Entity", None), ("Human", 0), ("Contributor", 1), ("Referee", 1), ("Session chair", 1),
              ("Publication", 0), ("Submission", 5), ("Long paper", 6), ("Poster paper", 6),
              ("Evaluation", 5), ("Happening", 0), ("Conference", 10), ("Training day", 10), ("Track", 10),
              ("Institution", 0), ("Funder", 14), ("Press", 14)]
THESAURUS = {("Person", "Human"), ("Reviewer", "Referee"), ("Organisation", "Institution"),
             ("Sponsor", "Funder"), ("Thing", "Entity"), ("Full paper", "Long paper"), ("Event", "Happening")}
N = len(ONTOLOGY_1)
REFERENCE = {(i, i) for i in range(N) if ONTOLOGY_1[i][0] != "Workshop"}   # Workshop has no counterpart


def edit_similarity(a, b):
    """1 - Levenshtein distance / length of the longer name (dynamic programming, one row at a time)."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (x != y))
    return 1 - row[-1] / max(len(a), len(b))


def triple_similarity(a, b):
    A, B = [{s[i:i + 3] for i in range(len(s) - 2)} for s in (f"  {a} ", f"  {b} ")]
    return 2 * len(A & B) / (len(A) + len(B))


def word_similarity(a, b):
    A, B = set(a.split()), set(b.split())
    return len(A & B) / len(A | B)


def children(ontology):
    return [[j for j, (_, parent) in enumerate(ontology) if parent == i] for i in range(N)]


def first_look(measure, thesaurus):
    S = np.array([[measure(a.lower(), b.lower()) for b, _ in ONTOLOGY_2] for a, _ in ONTOLOGY_1])
    if thesaurus:
        for i, (a, _) in enumerate(ONTOLOGY_1):
            for j, (b, _) in enumerate(ONTOLOGY_2):
                if (a, b) in THESAURUS:
                    S[i, j] = max(S[i, j], 0.9)
    return S


def propagate(S0, alpha, rounds=12):
    """Let similarity flow from parents and children into every pair."""
    kids1, kids2 = children(ONTOLOGY_1), children(ONTOLOGY_2)
    S = S0
    for _ in range(rounds if alpha > 0 else 0):
        new = S0.copy()
        for i in range(N):
            for j in range(N):
                evidence = []
                p, q = ONTOLOGY_1[i][1], ONTOLOGY_2[j][1]
                if p is not None and q is not None:
                    evidence.append(S[p, q])
                elif p is not None or q is not None:      # only one of them is the root
                    evidence.append(0)
                ci, cj = kids1[i], kids2[j]
                if ci or cj:                              # best partner for each child
                    best = sum(S[c, cj].max() for c in ci) if cj else 0
                    evidence.append(best / max(len(ci), len(cj)))
                new[i, j] = (1 - alpha) * S0[i, j] + alpha * np.mean(evidence)
        S = new
    return S


def extract(S, threshold, one_to_one=True):
    """Greedy: take the best pair, cross out its row and column, repeat."""
    pairs, rows, cols = set(), set(), set()
    for k in np.argsort(-S, axis=None, kind="stable"):
        i, j = divmod(int(k), N)
        if S[i, j] < threshold:
            break
        if not one_to_one or (i not in rows and j not in cols):
            pairs.add((i, j)), rows.add(i), cols.add(j)
    return pairs


def quality(pairs):
    right = len(pairs & REFERENCE)
    precision, recall = right / len(pairs) if pairs else 1, right / len(REFERENCE)
    return precision, recall, 2 * precision * recall / (precision + recall) if right else 0


# --- compute ------------------------------------------------------------
measure = {"edit": edit_similarity, "triples": triple_similarity, "words": word_similarity}[NAME_MEASURE]
S = propagate(first_look(measure, USE_THESAURUS), ALPHA)
alignment = extract(S, THRESHOLD, ONE_TO_ONE)
grid = np.linspace(0.05, 0.95, 91)
versions = {"names only": (False, 0), "+ thesaurus": (True, 0), "+ structure": (False, ALPHA),
            "+ both": (True, ALPHA)}
curves = {}
for name, (syn, a) in versions.items():
    similarity = propagate(first_look(measure, syn), a)
    curves[name] = [quality(extract(similarity, t))[2] for t in grid]

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 5), width_ratios=[1.25, 1], layout="constrained")
left.imshow(S, vmin=0, vmax=1)
for i, j in alignment:
    left.plot(j, i, "o", ms=11, mfc="none", mew=2, color="C2" if (i, j) in REFERENCE else "C7")
left.plot([], [], "o", ms=9, mfc="none", mew=2, color="C2", label="proposed, right")
left.plot([], [], "o", ms=9, mfc="none", mew=2, color="C7", label="proposed, wrong")
left.set_xticks(range(N), [b for b, _ in ONTOLOGY_2], rotation=60, ha="right")
left.set_yticks(range(N), [a for a, _ in ONTOLOGY_1])
left.grid(False)
left.set_title("similarity of every pair, and the alignment")
left.legend(loc="upper right", frameon=True)
for name, f1 in curves.items():
    right.plot(grid, f1, label=f"{name} (best {max(f1):.2f})", lw=2.4 if name == "+ both" else 1.5)
right.axvline(THRESHOLD, color="k", ls=":", lw=1)
right.set(title="quality of the alignment", xlabel="threshold", ylabel="F1", ylim=(0, 1))
right.legend()

p, r, f1 = quality(alignment)
print(f"links proposed   {len(alignment)}, right {len(alignment & REFERENCE)} of {len(REFERENCE)}")
print(f"precision {p:.2f}   recall {r:.2f}   F1 {f1:.2f}")
for i, j in sorted(alignment - REFERENCE):
    print(f"  wrong: {ONTOLOGY_1[i][0]} = {ONTOLOGY_2[j][0]} ({S[i, j]:.2f})")
plt.show()
