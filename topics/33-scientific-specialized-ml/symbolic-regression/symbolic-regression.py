"""Symbolic regression: breed formulas until a short one explains the data.

Formulas are trees of symbols. Several crowds of random trees compete, swap branches
and mutate; the best formula of every length is kept (the Pareto front).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
DATA = "planets"                     # planets (real), saturation, wave, radiation
OPERATORS = "+ - * / sqrt sin exp"   # try "+ - * /" for saturation
PRICE = 0.08                         # price per symbol
GENERATIONS = 20                     # enough for the planets; give the others 100 (about 20 s)
SEED = 1
ISLANDS, PER_ISLAND, MAX_SYMBOLS = 6, 80, 13

FUNCTIONS = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide, "sin": np.sin,
             "sqrt": lambda a: np.sqrt(np.abs(a)), "exp": lambda a: np.exp(np.minimum(a, 30))}
TWO = [o for o in OPERATORS.split() if o in "+-*/"]
ONE = [o for o in OPERATORS.split() if o not in "+-*/"]
rng = np.random.default_rng(SEED)
np.seterr(all="ignore")              # formulas that divide by zero simply get a bad score

LAWS = {"saturation": (lambda x: 2 * x / (0.5 + x), np.linspace(0.1, 5, 25), 9, 0.04),
        "wave": (lambda x: 0.5 * x + np.sin(2 * x), np.linspace(0, 6, 30), 10, 0.05),
        "radiation": (lambda x: x**3 / (np.exp(x) - 1), np.linspace(0.2, 6, 30), 11, 0.01)}
if DATA == "planets":                # distance from the Sun (Earth = 1) and length of the year
    X = np.array([0.3871, 0.7233, 1, 1.5237, 5.203, 9.537])
    Y = np.array([0.2408, 0.6152, 1, 1.8808, 11.862, 29.447])
    X_test, Y_test = np.array([19.19, 30.07]), np.array([84.02, 164.8])     # Uranus, Neptune
else:
    law, X, far, sd = LAWS[DATA]
    Y = law(X) + rng.normal(0, sd, len(X))
    X_test = np.linspace(X[-1], far, 8)[1:]
    Y_test = law(X_test)


# --- a formula is "x", a number, or a tuple (operator, part) / (operator, left, right) ---
def evaluate(f, x):
    if isinstance(f, tuple):
        return FUNCTIONS[f[0]](*(evaluate(part, x) for part in f[1:]))
    return x if isinstance(f, str) else np.full_like(x, f)


def size(f):
    return 1 + sum(map(size, f[1:])) if isinstance(f, tuple) else 1


def text(f):
    if isinstance(f, tuple):
        return f"{f[0]}({text(f[1])})" if len(f) == 2 else f"({text(f[1])} {f[0]} {text(f[2])})"
    return f if isinstance(f, str) else f"{f:.3g}"


def places(f, path=()):
    """The path to every symbol in the tree."""
    yield path
    if isinstance(f, tuple):
        for i, part in enumerate(f[1:], 1):
            yield from places(part, path + (i,))


def get(f, path):
    return get(f[path[0]], path[1:]) if path else f


def replace(f, path, new):
    if not path:
        return new
    i = path[0]
    return f[:i] + (replace(f[i], path[1:], new),) + f[i + 1:]


def pick(items):
    return items[rng.integers(len(items))]


def random_formula(depth):
    if depth == 0 or rng.random() < 0.25:
        return "x" if rng.random() < 0.6 else rng.normal(0, 2)
    o = pick(TWO + ONE)
    return (o, *(random_formula(depth - 1) for _ in range(2 if o in TWO else 1)))


def error(f):
    e = np.mean((evaluate(f, X) - Y)**2) / Y.var()
    return e if np.isfinite(e) else 1e9


def score(f, best):
    """Fine-tune the constants by small random steps; remember the best formula of each length."""
    e = error(f)
    constants = [p for p in places(f) if isinstance(get(f, p), float)]
    for k in range(6 if constants else 0):
        p = pick(constants)
        trial = replace(f, p, get(f, p) * (1 + rng.normal(0, 0.3 * 0.7**k)) + rng.normal(0, 0.1 * 0.7**k))
        if error(trial) < e:
            f, e = trial, error(trial)
    s = size(f)
    if s not in best or e < best[s][0]:
        best[s] = (e, f)
    return np.log10(e + 1e-5) + PRICE * s, e, f


def child(crowd):
    def parent():                    # tournament: the best of three random formulas
        return min((pick(crowd) for _ in range(3)), key=lambda z: z[0])[2]

    f, u = parent(), rng.random()
    path = pick(list(places(f)))
    if u < 0.4:                      # crossover: take a branch of another parent
        other = parent()
        return replace(f, path, get(other, pick(list(places(other)))))
    if u < 0.7:                      # mutation: a new random branch
        return replace(f, path, random_formula(2))
    if u < 0.85:                     # mutation: another operator
        part = get(f, path)
        if isinstance(part, tuple):
            f = replace(f, path, (pick(TWO if len(part) == 3 else ONE), *part[1:]))
        return f
    return random_formula(3)         # a newcomer


# --- search -------------------------------------------------------------
best = {}
islands = [[score(random_formula(3), best) for _ in range(PER_ISLAND)] for _ in range(ISLANDS)]
for generation in range(1, GENERATIONS + 1):
    for i, crowd in enumerate(islands):
        different = {f"{z[1]:.2e}": z for z in sorted(crowd, key=lambda z: -z[0])}        # drop duplicates
        new = sorted(different.values(), key=lambda z: z[0])[:PER_ISLAND // 4]            # the best survive
        while len(new) < PER_ISLAND:
            f = child(crowd)
            if size(f) <= MAX_SYMBOLS:
                new.append(score(f, best))
        islands[i] = new
    if generation % 8 == 0:          # one visitor from the neighbouring island
        for i in range(ISLANDS):
            islands[i][-1] = min(islands[(i + 1) % ISLANDS], key=lambda z: z[0])

front = []
for s in sorted(best):
    if not front or best[s][0] < 0.9 * front[-1][1]:
        front.append((s, *best[s]))
length, _, winner = min(front, key=lambda z: np.log10(z[1] + 1e-5) + PRICE * z[0])
cubic = np.polynomial.Polynomial.fit(X, Y, 3)

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
planets = DATA == "planets"
x = np.geomspace(X[0] / 1.5, X_test[-1] * 1.5, 300) if planets else np.linspace(X[0], X_test[-1], 300)
polynomial = np.where(cubic(x) > 0, cubic(x), np.nan) if planets else cubic(x)
left.plot(x, polynomial, "C1--", label="cubic polynomial")
left.plot(x, evaluate(winner, x), color="C0", label="formula found")
left.plot(X, Y, "ko", ms=5, label="data for the search")
left.plot(X_test, Y_test, "o", color="C2", ms=6, label="test: never shown to the search")
if planets:
    left.set(xscale="log", yscale="log", xlabel="distance from the Sun (Earth = 1)", ylabel="length of the year")
else:
    left.set(xlabel="x", ylabel="y", ylim=(min(Y.min(), Y_test.min()) - 0.5, 1.4 * max(Y.max(), Y_test.max())))
left.set_title(text(winner))
left.legend()
right.step([z[0] for z in front], [z[1] for z in front], "o-", where="post", color="0.5", mfc="C3", mec="C3")
right.plot(length, dict((z[0], z[1]) for z in front)[length], "o", ms=10, color="C0", label="best score")
right.set(yscale="log", title="best formula of each length", xlabel="symbols", ylabel="error / variance")
right.legend()

scale = Y_test if planets else Y.max()
for name, guess in [("formula found", evaluate(winner, X_test)), ("cubic polynomial", cubic(X_test))]:
    print(f"{name:<18} error beyond the data {np.sqrt(np.mean(((guess - Y_test) / scale)**2)):.1%}")
print("Pareto front:")
for s, e, f in front:
    print(f"{s:>3} symbols   error {e:.1e}   {text(f)}")
plt.show()
