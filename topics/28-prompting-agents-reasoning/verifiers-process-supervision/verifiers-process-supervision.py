"""Verifiers: check the result, or check every step?

A solver that makes slips calculates in many steps. A verifier rejects bad work, either at the very end
(then everything is written again) or after every step (then only this step is written again).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
VERIFIER = "nines"   # nines, elevens, units, redo, exact, none
STEPS = 10           # steps in the solution
SLIP = 0.15          # chance that a step contains a slip
SWAPPED = 0.3        # share of slips that swap two digits; the others are one wrong digit
PROBLEMS = 600
SEED = 11

MODULUS = {"nines": 9, "elevens": 11, "units": 10, "none": 1}
SAME_SLIP = 0.4      # the same model, doing it again, repeats its own slip this often
rng = np.random.default_rng(SEED)


def make_problem(n):
    """A start number and n operations, like the account of a small shop."""
    value = start = int(rng.integers(200, 1000))
    ops = []
    for _ in range(n):
        x = int(rng.integers(101, 1000))
        if value < 3000 and rng.random() < 0.3:
            op = ("*", int(rng.integers(2, 9)))
        elif value > x + 900 and rng.random() < 0.5:
            op = ("+", -x)
        else:
            op = ("+", x)
        ops.append(op)
        value = apply(op, value)
    return start, ops, value


def apply(op, value):
    return value * op[1] if op[0] == "*" else value + op[1]


def slip(value):
    """Write the number down with one mistake."""
    digits = list(str(abs(value)))
    pairs = [i for i in range(1, len(digits)) if digits[i] != digits[i - 1] and (i > 1 or digits[i] != "0")]
    if pairs and rng.random() < SWAPPED:
        i = rng.choice(pairs)
        digits[i - 1], digits[i] = digits[i], digits[i - 1]
    else:
        i = rng.integers(len(digits))
        first = i == 0 and len(digits) > 1
        digits[i] = rng.choice([d for d in "0123456789" if d != digits[i] and not (first and d == "0")])
    return int("".join(digits)) * (-1 if value < 0 else 1)


def write(op, value):
    right = apply(op, value)
    return slip(right) if rng.random() < SLIP else right


def accepts(written, right, again):
    """The verdict. A remainder test needs only the operands, never the right result itself."""
    if VERIFIER == "exact":
        return written == right
    if VERIFIER == "redo":
        return written == again
    return (written - right) % MODULUS[VERIFIER] == 0


def solve_checking_the_end(problem):
    start, ops, truth = problem
    written = 0
    while True:
        value = again = start
        for op in ops:
            right, new = apply(op, value), write(op, value)
            repeat = new != right and again == value and rng.random() < SAME_SLIP
            value, again = new, new if repeat else write(op, again)
        written += len(ops)
        if accepts(value, truth, again):
            return written, value == truth


def solve_checking_every_step(problem):
    value, ops, truth = problem
    written = 0
    for op in ops:
        while True:
            right, new = apply(op, value), write(op, value)
            again = new if new != right and rng.random() < SAME_SLIP else write(op, value)
            written += 1
            if accepts(new, right, again):
                break
        value = new
    return written, value == truth


def theory(n, change):
    """(steps written, share right) for both ways. change[r]: chance that a slip shifts the remainder by r."""
    sure = (1 - SLIP) * (1 - SLIP if VERIFIER == "redo" else 1)     # right and accepted
    passes = sure + SLIP * change[0]                                # accepted, right or wrong
    at_end = passes**n
    if VERIFIER in MODULUS:                                         # two slips can cancel each other
        error = np.eye(len(change))[0]
        for _ in range(n):
            m = np.arange(len(change))
            error = (1 - SLIP) * error + SLIP * np.array([change @ error[(r - m) % len(m)] for r in m])
        at_end = error[0]
    return (n / at_end, sure**n / at_end), (n / passes, (sure / passes) ** n)


# --- compute ------------------------------------------------------------
if VERIFIER in MODULUS:
    numbers = rng.integers(1000, 15000, 4000).tolist()
    shifts = [(slip(v) - v) % MODULUS[VERIFIER] for v in numbers]
    change = np.bincount(shifts, minlength=MODULUS[VERIFIER]) / len(shifts)
else:
    change = np.array([SAME_SLIP if VERIFIER == "redo" else 0.0])
writes = 2 if VERIFIER == "redo" else 1                             # doing it again is work, too

lengths = np.arange(1, 17)
curves = np.array([theory(n, change) for n in lengths])             # length, way, (cost, share right)
curves[..., 0] *= writes
ways = [("check at the end", solve_checking_the_end, "C1"),
        ("check every step", solve_checking_every_step, "C0")]
problems = [make_problem(STEPS) for _ in range(PROBLEMS)]
trials = min(PROBLEMS, int(2e5 / curves[STEPS - 1, 0, 0]) + 20)     # fewer when every one is expensive
measured = [np.mean([solve(p) for p in problems[:trials]], 0) * [writes, 1] for _, solve, _ in ways]

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
for w, (name, _, color) in enumerate(ways):
    left.semilogy(lengths, curves[:, w, 0], color=color, label=name)
    right.plot(lengths, curves[:, w, 1], color=color)
    left.plot(STEPS, measured[w][0], "o", color=color, mec="k")
    right.plot(STEPS, measured[w][1], "o", color=color, mec="k")
right.plot(lengths, (1 - SLIP) ** lengths, "--", color="0.5", label="no check")
left.plot([], [], "o", color="w", mec="k", label=f"{trials} simulated problems")
left.set(title="price: steps written per accepted solution", xlabel="steps in the solution")
right.set(title="share of accepted solutions that are right", xlabel="steps in the solution", ylim=(0, 1.03))
left.legend()
right.legend(loc="lower left")

print(f"verifier '{VERIFIER}' misses {change[0]:.0%} of the slips; {STEPS} steps, {SLIP:.0%} slips")
print(f"no check           {(1 - SLIP) ** STEPS:6.0%} right   {STEPS:8.1f} steps written")
for w, (name, _, _) in enumerate(ways):
    cost, ok = curves[STEPS - 1, w]
    print(f"{name:<19}{ok:6.0%} right   {cost:8.1f} steps written   "
          f"(simulated {measured[w][1]:.0%}, {measured[w][0]:.1f})")
plt.show()
