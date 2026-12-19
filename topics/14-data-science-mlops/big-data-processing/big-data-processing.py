"""Big data processing: map, shuffle and reduce, and one slow word.

The words of a simulated text are counted by many "computers". The counting is real, the seconds are
a simple model. The result is always the same; only the waiting changes. The page uses another hash
function, so other words share a computer there and the times differ a little.
"""
import zlib
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
COMPUTERS = 16
SKEW = 1.0              # 0 = all words equally frequent, 1 = like a language, up to 1.5
COMBINER = False        # add up equal words before they are sent
SPLIT_GIANTS = False    # spread very frequent words over all computers, then add up once more
SLOW = "no"             # one computer is 4 times slower: no, slow, backup (others start copies)
SEED = 1

N, VOCABULARY, PIECES = 40_000, 1000, 32
T_MAP, T_COMBINE, T_REDUCE = 0.5e-3, 0.1e-3, 0.75e-3        # seconds per word or pair
PLAN, FINISH = 1, 1                                         # seconds that cannot be split
rng = np.random.default_rng(SEED)

names = ["the", "of", "and", "to", "a", "in"] + [f"word{i}" for i in range(7, VOCABULARY + 1)]
weight = np.arange(1, VOCABULARY + 1) ** -SKEW
text = np.array(names)[rng.choice(VOCABULARY, size=N, p=weight / weight.sum())]


def map_piece(words):
    """Returns the pairs (word, number) that leave this piece."""
    return list(Counter(words).items()) if COMBINER else [(w, 1) for w in words]


def shuffle(pairs, computers):
    """A hash decides where a word goes, so equal words always meet on the same computer."""
    inbox = [[] for _ in range(computers)]
    size = Counter(w for w, _ in pairs)
    for i, (w, n) in enumerate(pairs):
        giant = SPLIT_GIANTS and size[w] > 0.005 * N
        inbox[i % computers if giant else zlib.crc32(w.encode()) % computers].append((w, n))
    return inbox


def reduce_inbox(inbox):
    total = Counter()
    for w, n in inbox:
        total[w] += n
    return total


all_pairs = [pair for piece in np.array_split(text, PIECES) for pair in map_piece(piece.tolist())]


def run_phase(needs, free, kind):
    """Give each task to the computer that is free first. Returns bars (computer, start, end, kind)."""
    bars = []
    for need in needs:
        c = free.argmin() if kind == "map" else len(bars)           # reduce: one fixed inbox each
        end = free[c] + need * (4 if SLOW != "no" and c == 0 else 1)
        bars.append([c, free[c], end, kind, need])
        free[c] = end
    mine = [b for b in bars if b[0] == 0]
    if SLOW == "backup" and mine and len(free) > 1:                 # a free computer repeats the last task
        helper = 1 + free[1:].argmin()
        end = free[helper] + mine[-1][4]
        if end < mine[-1][2]:
            bars.append([helper, free[helper], end, "backup copy", 0])
            mine[-1][2] = free[helper] = free[0] = end
    return bars


def job(computers):
    free = np.full(computers, float(PLAN))
    need = N / PIECES * (T_MAP + T_COMBINE * COMBINER)
    bars = run_phase([need] * PIECES, free, "map")
    free[:] = free.max()                                            # everybody waits for the last map
    inbox = shuffle(all_pairs, computers)
    bars += run_phase([len(b) * T_REDUCE for b in inbox], free, "shuffle + reduce")
    return bars, inbox, free.max() + (0.5 if SPLIT_GIANTS else 0) + FINISH


# --- compute ------------------------------------------------------------
bars, inbox, seconds = job(COMPUTERS)
counts = sum((reduce_inbox(b) for b in inbox), Counter())
assert counts == Counter(text.tolist())                             # the result never depends on the plan
alone = PLAN + FINISH + N * (T_MAP + T_COMBINE * COMBINER) + len(all_pairs) * T_REDUCE
sizes = np.array([len(b) for b in inbox])
largest = np.array([max(Counter(w for w, _ in b).values(), default=0) for b in inbox])
W = np.array([1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32])
speed_up = [alone / job(w)[2] for w in W]
f = (PLAN + FINISH) / alone

# --- draw ---------------------------------------------------------------
fig, axes = plt.subplot_mosaic("aa;bc", figsize=(10, 7.5), layout="constrained", height_ratios=[1.2, 1])
ax = axes["a"]
colors = {"map": "C0", "shuffle + reduce": "C1", "backup copy": "C2"}
for kind, color in colors.items():
    part = [b for b in bars if b[3] == kind]
    if part:
        c, start, end = np.array([b[:3] for b in part], float).T
        ax.barh(c, end - start, left=start, color=color, ec="white", label=kind)
ax.axvspan(0, PLAN, color="0.8")
ax.axvspan(max(b[2] for b in bars), seconds, color="0.8", label="planning, finishing")
ax.invert_yaxis()
ax.set(xlabel="seconds", ylabel="computer", xlim=(0, seconds))
ax.set_title(f"{COMPUTERS} computers: {seconds:.1f} s")
ax.legend()

ax = axes["b"]
ax.bar(range(COMPUTERS), sizes, color="C1", alpha=0.5, label="all words")
ax.bar(range(COMPUTERS), largest, color="C7", alpha=0.8, label="its most frequent word")
ax.axhline(sizes.mean(), color="k", ls="--", label="average")
ax.set(xlabel="computer", ylabel="pairs received")
ax.legend()

ax = axes["c"]
ax.plot(W, W, "--", color="0.4", label="ideal")
ax.plot(W, 1 / (f + (1 - f) / W), color="C3", label="Amdahl's limit")
ax.plot(W, speed_up, "o-", ms=4, color="C0", label="this job")
ax.plot(COMPUTERS, alone / seconds, "o", color="C7", ms=10)
ax.set(xlabel="computers", ylabel="speed-up", ylim=(0, 18))
ax.legend()

print("most frequent words:", ", ".join(f"{w} {n}" for w, n in counts.most_common(4)))
print(f"pairs sent: {len(all_pairs)}, fullest computer: {sizes.max() / sizes.mean():.1f} times the average")
print(f"1 computer {alone:.1f} s, {COMPUTERS} computers {seconds:.1f} s: {alone / seconds:.1f} times faster")
print(f"Amdahl allows {1 / (f + (1 - f) / COMPUTERS):.1f} with {COMPUTERS}, and never more than {1 / f:.0f}")
plt.show()
