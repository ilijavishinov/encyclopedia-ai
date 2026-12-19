"""Edit distance & string similarity.

Fills the edit-distance table for two strings and compares them with three other
measures. Then estimates the overlap of simulated document pairs with MinHash and LSH.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
A, B = "kitten", "sitting"    # try "martha", "marhta" or "New York City", "City of New York"
REPLACE_COST = 1.0
SWAP = False                  # count a swap of two neighbouring letters as one edit (Damerau)
K = 128                       # MinHash values kept per document
ROWS = 5                      # rows per band in LSH
PAIRS, SIZE = 150, 100        # simulated document pairs, pieces per document
SEED = 4


def edit_table(a, b):
    """D[i, j] = cheapest way to turn the first i letters of a into the first j letters of b."""
    D = np.zeros((len(a) + 1, len(b) + 1))
    D[:, 0], D[0, :] = np.arange(len(a) + 1), np.arange(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            same = a[i - 1] == b[j - 1]
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (0 if same else REPLACE_COST))
            if SWAP and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                D[i, j] = min(D[i, j], D[i - 2, j - 2] + 1)
    return D


def walk_back(D, a, b):
    """Follow the choices from the bottom right corner to the top left one."""
    i, j, path = len(a), len(b), []
    while i or j:
        both = i > 0 and j > 0
        same = both and a[i - 1] == b[j - 1]
        swapped = SWAP and i > 1 and j > 1 and not same and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]
        if swapped and D[i, j] == D[i - 2, j - 2] + 1:
            step, move = "swap", (2, 2)
        elif both and D[i, j] == D[i - 1, j - 1] + (0 if same else REPLACE_COST):
            step, move = "keep" if same else "replace", (1, 1)
        elif i and D[i, j] == D[i - 1, j] + 1:
            step, move = "delete", (1, 0)
        else:
            step, move = "insert", (0, 1)
        path.append((i, j, step))
        i, j = i - move[0], j - move[1]
    return path[::-1]


def jaro_winkler(a, b):
    reach = max(0, max(len(a), len(b)) // 2 - 1)      # a letter may match only nearby
    used, in_a = [False] * len(b), []
    for i, ch in enumerate(a):
        for j in range(max(0, i - reach), min(len(b), i + reach + 1)):
            if not used[j] and b[j] == ch:
                used[j] = True
                in_a.append(ch)
                break
    m = len(in_a)
    if m == 0:
        return 0.0
    in_b = [ch for ch, u in zip(b, used) if u]
    t = sum(x != y for x, y in zip(in_a, in_b)) / 2
    jaro = (m / len(a) + m / len(b) + (m - t) / m) / 3
    prefix = next((i for i, (x, y) in enumerate(zip(a[:4], b[:4])) if x != y), min(4, len(a), len(b)))
    return jaro + 0.1 * prefix * (1 - jaro)


def jaccard(x, y): return len(set(x) & set(y)) / len(set(x) | set(y))


def letter_pairs(s):
    s = f" {s.lower()} "
    return [s[i:i + 2] for i in range(len(s) - 1)]


# --- compute: two strings -----------------------------------------------
D = edit_table(A, B)
path = walk_back(D, A, B)
similarity = {
    "1 - edits / length": 1 - min(1, D[-1, -1] / max(len(A), len(B))),
    "Jaro-Winkler": jaro_winkler(A, B),
    "Jaccard, letter pairs": jaccard(letter_pairs(A), letter_pairs(B)),
    "Jaccard, whole words": jaccard(A.lower().split(), B.lower().split()),
}

# --- compute: MinHash on simulated documents (sets of random numbers) ----
rng = np.random.default_rng(SEED)
prime = 2**31 - 1
slope, offset = rng.integers(1, prime, K), rng.integers(0, prime, K)      # K random hash functions


def min_hash(pieces): return ((pieces[:, None] * slope + offset) % prime).min(axis=0)


true, estimate, picked = np.zeros(PAIRS), np.zeros(PAIRS), np.zeros(PAIRS, bool)
bands = K // ROWS
for n in range(PAIRS):
    target = (n + 0.5) / PAIRS
    shared = round(2 * SIZE * target / (1 + target))
    ids = rng.integers(0, prime, 2 * SIZE - shared)                       # all pieces of both documents
    equal = min_hash(ids[:SIZE]) == min_hash(ids[SIZE - shared:])
    true[n], estimate[n] = shared / len(ids), equal.mean()
    picked[n] = equal[:bands * ROWS].reshape(bands, ROWS).all(axis=1).any()   # one whole band agrees

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["table", "bars"], ["table", "hash"]], figsize=(10.5, 6), height_ratios=[1, 2.2],
                             layout="constrained")
t = ax["table"]
t.imshow(D, vmax=2.2 * D.max(), aspect="auto")
for (i, j), value in np.ndenumerate(D):
    t.text(j, i, f"{value:g}", ha="center", va="center", fontsize=9)
colors = {"keep": "C2", "replace": "C1", "insert": "C3", "delete": "C7", "swap": "C6"}
for i, j, step in path:
    t.add_patch(plt.Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, ec=colors[step], lw=2.5))
for step in dict.fromkeys(s for *_, s in path):
    t.plot([], [], "s", mfc="none", mec=colors[step], mew=2, label=step)
t.set_xticks(range(len(B) + 1), [""] + list(B))
t.set_yticks(range(len(A) + 1), [""] + list(A))
t.xaxis.tick_top()
t.grid(False)
t.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncols=5)
bars = ax["bars"].barh(list(similarity), similarity.values(), color="C0")
ax["bars"].bar_label(bars, fmt=" %.2f", fontsize=9)
ax["bars"].set(xlim=(0, 1.1), title=f"how similar are {A!r} and {B!r}?")
ax["bars"].invert_yaxis()
x = np.linspace(0, 1, 200)
h, error = ax["hash"], 2 * np.sqrt(x * (1 - x) / K)
h.fill_between(x, x - error, x + error, alpha=0.15, label="±2 standard errors")
h.plot(x, 1 - (1 - x**ROWS)**bands, "C1", lw=2, label="chance of being picked by LSH")
h.scatter(true[~picked], estimate[~picked], s=14, color="0.6", label="pair skipped")
h.scatter(true[picked], estimate[picked], s=14, color="C0", label="pair picked")
h.set(xlabel="true Jaccard similarity", ylabel="MinHash estimate / probability",
      title=f"{K} MinHash values, {bands} bands of {ROWS}")
h.legend(loc="upper left")

print(f"edit distance         {D[-1, -1]:g}   ({', '.join(s for *_, s in path)})")
for name, value in similarity.items():
    print(f"{name:<22}{value:.3f}")
print(f"LSH threshold         {(1 / bands)**(1 / ROWS):.2f}")
print(f"typical MinHash error {np.sqrt(np.mean((estimate - true)**2)):.3f}")
print(f"similar pairs missed  {(~picked & (true >= 0.7)).sum()} of {(true >= 0.7).sum()}")
plt.show()
