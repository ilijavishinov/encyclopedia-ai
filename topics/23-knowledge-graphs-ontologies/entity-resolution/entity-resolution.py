"""Entity resolution & record linkage.

Generates records of people with typing errors, learns Fellegi-Sunter match
weights with EM (no labels), links pairs above a threshold and clusters them.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
THRESHOLD = 0.0          # link pairs with a match weight above this (bits)
ERROR_RATE = 0.12        # chance that a field is corrupted
BLOCKING = "none"        # none, initial, year, both, city
WEIGHTS_FROM = "EM"      # EM, labels
SEED = 3
N_PEOPLE = 160

FIRST = """
    Maria Peter Anna Paul Laura Thomas Julia David Elena Martin Sofia Daniel Clara Robert Nina Lukas
    Irene Victor Paula Simon Greta Oscar Judith Felix Amira Hassan Yusuf Leila Wei Mei Priya Arjun
    Carmen Diego Olga Ivan""".split()
LAST = """
    Schmidt Miller Weber Garcia Jones Novak Rossi Silva Becker Martin Keller Hansen Lopez Wagner Fischer
    Kowalski Brandt Moreau Petrov Nguyen Okafor Larsen Vogel Haddad Costa Dubois Horvat Lindberg Yamada
    Castillo Reinhardt Fontaine Zielinski Papadakis Achterberg Oyelaran Quinteros Vandenberg Szymanski
    Thorvaldsen""".split()
CITY = "Bonn Leeds Lyon Porto Turin Ghent Graz Malmo".split()
FIELDS = ["first name", "surname", "birth year", "city"]
SAME, SIMILAR, DIFFERENT, MISSING = range(4)
rng = np.random.default_rng(SEED)


def typo(s):
    i, letter = rng.integers(1, len(s)), rng.choice(list("aeinrstl"))
    if rng.random() < 0.12:
        return letter.upper() + s[1:]                       # wrong first letter: fatal for blocking
    dropped, replaced = s[:i] + s[i + 1:], s[:i] + letter + s[i + 1:]
    swapped = s[:i - 1] + s[i] + s[i - 1] + s[i + 1:]
    return [dropped, replaced, swapped][rng.integers(3)]


def make_records():
    common_first = lambda names: names[int(len(names) * rng.random()**1.8)]     # early names are more common
    people, records, owner = [], [], []
    for i in range(N_PEOPLE):
        year = int(rng.integers(1940, 2000))
        if i > 4 and rng.random() < 0.25:                   # a relative: same surname and city
            kin = people[rng.integers(i)]
            people.append((kin[0] if rng.random() < 0.2 else common_first(FIRST), kin[1], year, kin[3]))
        else:
            people.append((common_first(FIRST), common_first(LAST), year, str(rng.choice(CITY))))
        for _ in range(rng.choice([1, 2, 3, 4], p=[0.35, 0.35, 0.18, 0.12])):
            bad = rng.random(4) < ERROR_RATE
            first, last, year, city = people[i]
            row = [typo(first) if bad[0] else first, typo(last) if bad[1] else last,
                   year + int(rng.choice([-10, -1, 1, 10, 2, -3])) if bad[2] else year,
                   str(rng.choice(CITY)) if bad[3] else city]
            records.append([None if rng.random() < 0.04 else v for v in row])
            owner.append(i)
    return records, np.array(owner)


def jaro_winkler(a, b):
    """Share of letters that occur at about the same place, with a bonus for an equal beginning."""
    reach, used, matched = max(0, max(len(a), len(b)) // 2 - 1), set(), []
    for i, x in enumerate(a):
        for j in range(max(0, i - reach), min(len(b), i + reach + 1)):
            if j not in used and b[j] == x:
                used.add(j), matched.append(x)
                break
    if not matched:
        return 0
    m, swapped = len(matched), sum(x != b[j] for x, j in zip(matched, sorted(used))) / 2
    jaro = (m / len(a) + m / len(b) + (m - swapped) / m) / 3
    prefix = next((k for k in range(4) if k >= min(len(a), len(b)) or a[k] != b[k]), 4)
    return jaro + 0.1 * prefix * (1 - jaro)


def compare(values, field):
    """Level of agreement for all pairs of records in one field."""
    distinct = sorted({v for v in values if v is not None})
    level = np.full((len(distinct) + 1,) * 2, DIFFERENT)
    for i, a in enumerate(distinct):
        for j, b in enumerate(distinct[:i]):
            close = {"city": False, "birth year": sum(x != y for x, y in zip(str(a), str(b))) == 1}.get(field)
            if close is None:
                close = jaro_winkler(a, b) >= 0.85
            level[i, j] = level[j, i] = SIMILAR if close else DIFFERENT
    np.fill_diagonal(level, SAME)
    level[-1], level[:, -1] = MISSING, MISSING              # last row and column stand for a missing value
    code = np.array([distinct.index(v) if v is not None else len(distinct) for v in values])
    return level[code[I], code[J]]


def rates(levels, weight):
    """Share of same / similar / different among the (weighted) pairs, one row per field."""
    counts = np.array([np.bincount(lv, weight, minlength=4)[:3] for lv in levels.T]) + 1e-3
    return counts / counts.sum(1, keepdims=True)


# --- compute ------------------------------------------------------------
records, owner = make_records()
I, J = np.tril_indices(len(records), -1)
columns = list(zip(*records))
levels = np.stack([compare(c, f) for c, f in zip(columns, FIELDS)], axis=1)
same = owner[I] == owner[J]

if WEIGHTS_FROM == "labels":
    m, u, lam = rates(levels, same.astype(float)), rates(levels, (~same).astype(float)), same.mean()
else:
    u = rates(levels, np.ones(len(I)))                      # random pairs are nearly all strangers
    m, lam = np.tile([0.8, 0.1, 0.1], (4, 1)), 0.01
    for iteration in range(100):
        bits = np.c_[np.log2(m / u), np.zeros(4)]           # missing values carry 0 bits
        W = np.log2(lam / (1 - lam)) + bits[np.arange(4), levels].sum(1)
        g = 1 / (1 + 2.0**-W)                               # E-step: probability that the pair is a match
        m, old, lam = rates(levels, g), lam, g.mean()       # M-step: recount with these probabilities
        if abs(lam - old) < 1e-9:
            break
bits = np.c_[np.log2(m / u), np.zeros(4)]
prior = np.log2(lam / (1 - lam))
W = prior + bits[np.arange(4), levels].sum(1)

initial = np.array([r[1][0] if r[1] else f"?{i}" for i, r in enumerate(records)])
keys = {"initial": initial[I] == initial[J], "year": levels[:, 2] == SAME, "city": levels[:, 3] == SAME}
compared = np.ones(len(I), bool) if BLOCKING == "none" else \
    keys["initial"] | keys["year"] if BLOCKING == "both" else keys[BLOCKING]


def cluster(linked):
    """Connected components: give both sides of every link the same label until nothing changes."""
    label = np.arange(len(records))
    for i, j in zip(I[linked], J[linked]):
        label[label == label[i]] = label[j]
    return label


def quality(threshold):
    linked = compared & (W >= threshold)
    label = cluster(linked)
    together = label[I] == label[J]
    return [(linked & same).sum() / max(1, linked.sum()), (linked & same).sum() / same.sum(),
            (together & same).sum() / max(1, together.sum()), np.bincount(label).max(), len(set(label))]


thresholds = np.arange(-8, 8.1, 1)
curves = np.array([quality(t) for t in thresholds])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(12, 4), width_ratios=[1.3, 1, 1], layout="constrained")
bins = np.arange(np.floor(W.min()), 13)
ax[0].hist([W[compared & ~same], W[compared & same]], bins, color=["C1", "C2"],
           label=["different people", "same person"])
ax[0].axvline(THRESHOLD, color="k", label="threshold")
ax[0].set(title="match weights of all compared pairs", xlabel="W (bits)", ylabel="pairs", yscale="log")
ax[0].legend()
x = np.arange(4)
for k, (name, color) in enumerate([("same", "C2"), ("similar", "C3"), ("different", "C1")]):
    shown = bits[:, k].copy()
    if k == SIMILAR:
        shown[3] = 0                                        # cities are only compared as same or different
    ax[1].bar(x + 0.27 * (k - 1), shown, 0.25, color=color, label=name)
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set(title="evidence per field", ylabel="bits", xticks=x, xticklabels=FIELDS)
ax[1].legend(loc="lower right")
for k, name in enumerate(["precision of links", "recall of links", "precision after clustering"]):
    ax[2].plot(thresholds, curves[:, k], label=name)
ax[2].axvline(THRESHOLD, color="k", lw=1)
ax[2].set(title="effect of the threshold", xlabel="threshold (bits)", ylim=(0, 1.03))
ax[2].legend(loc="lower right")

precision, recall, after, largest, entities = quality(THRESHOLD)
print(f"records {len(records)}, pairs compared {compared.sum():,} of {len(I):,}")
print(f"true pairs that meet        {(compared & same).sum() / same.sum():.1%}")
print(f"prior weight                {prior:.1f} bits")
print(f"links: precision {precision:.1%}, recall {recall:.1%}")
print(f"after clustering: precision {after:.1%}, largest cluster {largest:.0f} records")
print(f"entities found {entities:.0f} (true {N_PEOPLE})")
plt.show()
