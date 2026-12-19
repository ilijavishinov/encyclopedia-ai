"""Dynamic programming: edit distance.

Fills the table of cheapest edits between all prefixes of two words, walks back
through it to recover the alignment, and counts how much work the table saves.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WORD_A = "INTENTION"     # rows
WORD_B = "EXECUTION"     # columns
SUBSTITUTION_COST = 1.0  # 0 to 3; inserting or deleting a letter costs 1

# name: (rows to step back, columns to step back, symbol in the printed alignment)
MOVES = {"match": (1, 1, "|"), "substitute": (1, 1, "s"), "delete": (1, 0, "d"), "insert": (0, 1, "i")}


def edit_table(a, b):
    """D[i, j] = cheapest way to turn the first i letters of a into the first j letters of b."""
    D = np.zeros((len(a) + 1, len(b) + 1))
    D[:, 0] = np.arange(len(a) + 1)                    # only deletions
    D[0, :] = np.arange(len(b) + 1)                    # only insertions
    choice = {(i, 0): "delete" for i in range(1, len(a) + 1)}
    choice |= {(0, j): "insert" for j in range(1, len(b) + 1)}
    for i in range(1, len(a) + 1):                     # row by row: the three neighbours are always ready
        for j in range(1, len(b) + 1):
            same = a[i - 1] == b[j - 1]
            options = {
                "match" if same else "substitute": D[i - 1, j - 1] + (0 if same else SUBSTITUTION_COST),
                "delete": D[i - 1, j] + 1,
                "insert": D[i, j - 1] + 1,
            }
            choice[i, j] = min(options, key=options.get)
            D[i, j] = options[choice[i, j]]
    return D, choice


def backtrace(choice, i, j):
    """Follow the winning choices from the bottom-right cell back to the start."""
    cells, moves = [(i, j)], []
    while i or j:
        moves.append(choice[i, j])
        i, j = i - MOVES[moves[-1]][0], j - MOVES[moves[-1]][1]
        cells.append((i, j))
    return cells[::-1], moves[::-1]


def naive_calls(m, n):
    """Number of calls plain recursion makes: it solves the same prefix pairs again and again."""
    calls = np.ones((m + 1, n + 1))
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            calls[i, j] = 1 + calls[i - 1, j] + calls[i, j - 1] + calls[i - 1, j - 1]
    return calls[m, n]


# --- compute ------------------------------------------------------------
a, b = WORD_A.upper(), WORD_B.upper()
m, n = len(a), len(b)
D, choice = edit_table(a, b)
cells, moves = backtrace(choice, m, n)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.8), width_ratios=[1.3, 1], layout="constrained")
left.imshow(D, vmin=0, vmax=1.7 * max(D.max(), 1))
for (i, j), value in np.ndenumerate(D):
    left.text(j, i, f"{value:g}", ha="center", va="center", weight="bold" if (i, j) in cells else "normal")
rows, columns = np.array(cells).T
left.plot(columns, rows, color="C1", lw=14, alpha=0.35, solid_capstyle="round", solid_joinstyle="round")
left.set_xticks(range(n + 1), ["ε", *b], fontsize=12)
left.set_yticks(range(m + 1), ["ε", *a], fontsize=12)
left.xaxis.tick_top()
left.grid(False)
left.spines[:].set_visible(False)
left.tick_params(length=0)
left.set_xlabel(f"cost of turning the first letters of {a} (down)\ninto the first letters of {b} (across)")
left.set_title("orange: cheapest path = the alignment")

lengths = np.arange(1, 21)
right.semilogy(lengths, [naive_calls(k, k) for k in lengths], color="C7", label="plain recursion: calls")
right.semilogy(lengths, (lengths + 1)**2, color="C0", label="dynamic programming: table cells")
right.plot((m + n) / 2, naive_calls(m, n), "o", color="C7")
right.plot((m + n) / 2, (m + 1) * (n + 1), "o", color="C0", label="your two words")
right.set(title="work for two words of length n", xlabel="word length n", xticks=range(0, 21, 4))
right.legend()

print(f"edit distance      {D[m, n]:g}")
rows_a, rows_b = iter(a), iter(b)
print("A:  " + "".join("-" if move == "insert" else next(rows_a) for move in moves))
print("    " + "".join(MOVES[move][2] for move in moves))
print("B:  " + "".join("-" if move == "delete" else next(rows_b) for move in moves))
print("moves              " + ", ".join(f"{moves.count(k)} {k}" for k in MOVES))
print(f"table cells        {(m + 1) * (n + 1)}")
print(f"plain recursion    {naive_calls(m, n):.3g} calls")
plt.show()
