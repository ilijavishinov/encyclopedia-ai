"""Quasi-Monte Carlo: points that spread out on purpose.

Builds Halton, Sobol' and golden-ratio points from scratch, measures how evenly
they fill a square, and compares their integration error with random points.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PAIR = 1              # show coordinates PAIR and PAIR + 1 (1 to 9; try 9)
N = 256               # points shown in the upper plots
FUNCTION = "smooth"   # smooth, decay (later inputs matter less), jump (is the sum of the inputs below d/2?)
DIMENSION = 2         # dimension of the integral in the lower plot (2 to 10)
RUNS = 16             # randomised repetitions used to measure the error
SEED = 4

PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
BITS = 30
# Sobol' parameters of Joe & Kuo (2008) for coordinates 2 to 10: degree, polynomial, first direction numbers
JOE_KUO = [(1, 0, [1]), (2, 1, [1, 3]), (3, 1, [1, 3, 1]), (3, 2, [1, 1, 1]), (4, 1, [1, 1, 3, 3]),
           (4, 4, [1, 3, 5, 13]), (5, 2, [1, 1, 5, 5, 17]), (5, 4, [1, 1, 5, 5, 5]),
           (5, 7, [1, 1, 7, 11, 19])]
rng = np.random.default_rng(SEED)


def halton(n, d):
    """Write 1, 2, 3, ... in a prime base and mirror the digits behind the point."""
    out = np.zeros((n, d))
    for j in range(d):
        i, scale = np.arange(1, n + 1), 1.0
        while i.any():
            scale /= PRIMES[j]
            out[:, j] += scale * (i % PRIMES[j])
            i = i // PRIMES[j]
    return out


def direction_numbers(j):
    """The integers that Sobol' coordinate j (0-based) combines by XOR."""
    if j == 0:
        return [1 << (BITS - 1 - k) for k in range(BITS)]
    degree, polynomial, start = JOE_KUO[j - 1]
    v = [m << (BITS - 1 - k) for k, m in enumerate(start)]
    for k in range(degree, BITS):
        new = v[k - degree] ^ (v[k - degree] >> degree)
        for i in range(1, degree):
            if (polynomial >> (degree - 1 - i)) & 1:
                new ^= v[k - i]
        v.append(new)
    return v


def scramble(v):
    """Mix every bit with a random selection of the bits above it: random, but just as even."""
    rows = [(1 << (BITS - 1 - b)) | (int(rng.integers(1 << b)) << (BITS - b)) for b in range(BITS)]
    return [sum((bin(x & row).count("1") & 1) << (BITS - 1 - b) for b, row in enumerate(rows)) for x in v]


def sobol(n, d, randomise=False):
    """Point i is the XOR of the direction numbers selected by the binary digits of i."""
    i, out = np.arange(n), np.zeros((n, d))
    for j in range(d):
        v = direction_numbers(j)
        x = np.full(n, int(rng.integers(1 << BITS)) if randomise else 0)
        for k, number in enumerate(scramble(v) if randomise else v):
            x ^= ((i >> k) & 1) * number
        out[:, j] = (x + 0.5 * randomise) / 2**BITS
    return out


def golden(n, d):
    """Multiples of irrational numbers, wrapped around (a Kronecker sequence)."""
    root = 1.5
    for _ in range(60):                     # solves root^(d+1) = root + 1 (d = 1: the golden ratio)
        root = (1 + root)**(1 / (d + 1))
    return (0.5 + np.arange(1, n + 1)[:, None] * root**-np.arange(1.0, d + 1)) % 1


def unevenness(p):
    """L2 star discrepancy: root-mean-square of |share of points in a box − area| (Warnock's formula)."""
    pairs = np.prod(1 - np.maximum(p[:, None], p[None]), axis=2)
    return np.sqrt(1 / 9 - np.prod(1 - p**2, axis=1).mean() / 2 + pairs.mean())


def f(x):                                   # exact averages: 1, 1 and 1/2
    wave = np.pi / 2 * np.sin(np.pi * x)
    if FUNCTION == "smooth":
        return wave.prod(axis=1)
    if FUNCTION == "decay":
        return np.prod(1 + (wave - 1) / np.arange(1, x.shape[1] + 1)**2, axis=1)
    return (x.sum(axis=1) < x.shape[1] / 2).astype(float)


# --- typical error for n = 16, 32, ..., 4096 ------------------------------
truth = 0.5 if FUNCTION == "jump" else 1.0
sizes = 2**np.arange(4, 13)
shift = lambda points: (points + rng.random(DIMENSION)) % 1        # randomisation for Halton and golden
makers = {"random": lambda: rng.random((4096, DIMENSION)),
          "golden ratio": lambda: shift(golden(4096, DIMENSION)),
          "Halton": lambda: shift(halton(4096, DIMENSION)),
          "Sobol'": lambda: sobol(4096, DIMENSION, randomise=True)}
error = {}
for name, make in makers.items():
    runs = [np.cumsum(f(make()))[sizes - 1] / sizes - truth for _ in range(RUNS)]
    error[name] = np.sqrt(np.mean(np.square(runs), axis=0))

# --- draw ---------------------------------------------------------------
colors = {"random": "C0", "golden ratio": "C6", "Halton": "C2", "Sobol'": "C1"}
fig = plt.figure(figsize=(9, 7.5), layout="constrained")
upper, lower = fig.subfigures(2, 1, height_ratios=[1, 1.1])
first = PAIR - 1
sets = {"random": rng.random((N, 2)), "Halton": halton(N, PAIR + 1)[:, first:],
        "Sobol'": sobol(N, PAIR + 1)[:, first:]}
for a, (name, p) in zip(upper.subplots(1, 3), sets.items()):
    a.scatter(*p.T, s=9, color=colors[name])
    a.set(title=f"{name}: unevenness {unevenness(p):.4f}", aspect="equal", xlim=(0, 1), ylim=(0, 1),
          xlabel=f"coordinate {PAIR}", ylabel=f"coordinate {PAIR + 1}", xticks=[0, 0.5, 1], yticks=[0, 0.5,
                                                                                                    1])
    a.grid(False)
ax = lower.subplots()
for name, e in error.items():
    ax.loglog(sizes, e, "o--" if name == "random" else "o-", color=colors[name], label=name)
ax.set(title=f'typical error, function "{FUNCTION}" in {DIMENSION} dimensions', xlabel="number of points n",
       ylabel="root-mean-square error", xticks=sizes, xticklabels=sizes)
ax.minorticks_off()
ax.legend()

print(f"unevenness at n = {N} (random points on average: {np.sqrt((1 / 4 - 1 / 9) / N):.4f})")
for name, p in sets.items():
    print(f"  {name:<14}{unevenness(p):.4f}")
print("error at n = 4096")
for name, e in error.items():
    print(f"  {name:<14}{e[-1]:.2e}   random / this = {error['random'][-1] / e[-1]:,.1f}")
plt.show()
