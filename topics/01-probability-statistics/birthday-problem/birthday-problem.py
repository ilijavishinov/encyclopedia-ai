"""The birthday problem & coincidences.

Computes the chance that some pair among n people shares a value, compares it with the chance that
somebody matches YOUR value, and checks it by filling 2000 random rooms.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SPACE = "days"   # days, pin, hash32, hash64
N = 23           # number of people / items; 50% is reached at 23 days, 119 PINs, about 77,000 32-bit hashes
ROOMS = 2000     # simulated rooms (days and pin only)
SEED = 31

SPACES = {       # name: (number of equally likely values d, largest n plotted)
    "days": (365, 100),
    "pin": (10_000, 400),
    "hash32": (2**32, 300_000),
    "hash64": (2**64, 20_000_000_000),
}
MONTHS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
MONTH_NAMES = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def p_match(n, d):
    """1 - product of (1 - k/d): every newcomer must avoid the k values already taken."""
    if n > d:
        return 1.0                                   # more people than values: a match is certain
    if n <= 200_000:
        log_distinct = np.log1p(-np.arange(n) / d).sum()
    else:                                            # two terms of log(1 - x) = -x - x²/2, summed over k
        log_distinct = -n * (n - 1) / (2 * d) - n * (n - 1) * (2 * n - 1) / (12 * d**2)
    return 1 - np.exp(log_distinct)


def p_approx(n, d):
    """The chance of no match is about exp(-number of pairs / d)."""
    return 1 - np.exp(-n * (n - 1) / (2 * d))


def p_yours(n, d):
    """Somebody among the n - 1 others matches one given value."""
    return -np.expm1((n - 1) * np.log1p(-1 / d)) + 0.0


def n_for_half(d):
    """Smallest n with at least a 50% chance of a match, searched from just below sqrt(2 d ln 2)."""
    n = max(1, int(np.sqrt(2 * d * np.log(2))) - 2)
    while p_match(n, d) < 0.5:
        n += 1
    return n


# --- compute ------------------------------------------------------------
d, n_max = SPACES[SPACE]
small = d <= 10_000                                  # few enough values to simulate and draw
curve_n = np.unique(np.linspace(1, n_max, min(n_max, 300)).round())
exact = [p_match(int(n), d) for n in curve_n]
if small:
    rooms = np.random.default_rng(SEED).integers(0, d, (ROOMS, N))
    in_order = np.sort(rooms, axis=1)                # equal neighbours after sorting are a match
    simulated = (np.diff(in_order, axis=1) == 0).any(1).mean()

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.5), height_ratios=[1.2, 1], layout="constrained")
top.axhline(0.5, color="0.6", ls=":", lw=1)
top.plot(curve_n, p_yours(curve_n, d), color="C2", label="P(someone matches YOUR value)")
top.plot(curve_n, exact, color="C0", lw=2.6, label="P(some pair matches), exact")
top.plot(curve_n, p_approx(curve_n, d), "--", color="C1", label="approximation 1 − exp(−n(n−1)/2d)")
top.axvline(N, color="k", ls=":", lw=1)
top.plot(N, p_match(N, d), "o", color="C0")
top.plot(N, p_yours(N, d), "o", color="C2", ms=5)
top.set(title=f"{SPACE}: {d:,} possible values", xlabel="number of people / items n", ylabel="probability",
        xlim=(0, max(n_max, 1.05 * N)), ylim=(0, 1.03))
top.legend(loc="center right")

if small:                                            # the first room, on a calendar or a 100 x 100 grid
    if SPACE == "days":
        row = np.repeat(np.arange(12), MONTHS)
        column = np.concatenate([np.arange(1, length + 1) for length in MONTHS])
        bottom.scatter(column, row, s=110, marker="s", color="0.92")
        bottom.set(yticks=range(12), yticklabels=MONTH_NAMES, xlabel="day")
    else:
        row, column = np.divmod(np.arange(d), 100)
        bottom.set(xlabel="last two digits", ylabel="first two digits", xlim=(-2, 101), ylim=(-2, 101))
    values, counts = np.unique(rooms[0], return_counts=True)
    for who, color, name in [(counts == 1, "C0", "taken once"), (counts > 1, "C7", "shared")]:
        bottom.scatter(column[values[who]], row[values[who]], s=110 if SPACE == "days" else 22, marker="s",
                       color=color, label=f"{name} ({who.sum()})")
    bottom.invert_yaxis()
    bottom.grid(False)
    bottom.set_title(f"one random room of {N}")
    bottom.legend(loc="center left", bbox_to_anchor=(1, 0.5))
else:                                                # too many cells to draw: show the square-root law
    sizes = np.logspace(2, 20, 100)
    bottom.loglog(sizes, sizes * np.log(2), color="C2", label="to match YOUR value: d · ln 2")
    bottom.loglog(sizes, np.sqrt(2 * sizes * np.log(2)), color="C0", label="for some pair: 1.18 · √d")
    for name, (values, _) in SPACES.items():
        bottom.plot(values, n_for_half(values), "o", color="C0")
        bottom.annotate(name, (values, n_for_half(values)), (4, -12), textcoords="offset points", fontsize=8)
    bottom.set(title="items needed for a 50% chance", xlabel="number of possible values d", ylabel="n",
               ylim=(1, 1e21))
    bottom.legend(loc="upper left")

print(f"n = {N:,}, d = {d:,}")
print(f"P(some pair matches)      {p_match(N, d):.1%}   approximation {p_approx(N, d):.1%}")
print(f"P(someone matches yours)  {p_yours(N, d):.1%}")
print(f"expected matching pairs   {N * (N - 1) / 2 / d:.3f}")
print(f"n needed for 50%          {n_for_half(d):,}   (1.1774·√d = {1.1774 * d**0.5:,.0f})")
if small:
    print(f"simulated                 {simulated:.1%} of {ROOMS} rooms contain a match")
plt.show()
