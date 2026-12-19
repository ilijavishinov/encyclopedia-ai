"""Homomorphic encryption: calculating with locked numbers.

A small but real version of the BFV scheme (Brakerski; Fan & Vercauteren, 2012): add and multiply encrypted
numbers, and watch the noise grow. Then secret sharing among three servers. A toy: far too small to be secure.
"""
import math

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
X = 3                    # the secret number
Q_BITS = 50              # size of the ciphertext clock: q = 2**Q_BITS
T_BITS = 7               # messages live on a clock with t = 2**T_BITS places
COLLUDING = 2            # secret sharing: how many of the three servers work together
SEED = 1
N, NOISE, DIGIT = 32, 3.2, 10   # length of the polynomials (real: 4096 or more), noise, bits per digit

rng = np.random.default_rng(SEED)
q, t = 2**Q_BITS, 2**T_BITS
STEP = q // t                   # width of one sector


# Polynomials are arrays of Python integers (dtype=object), so they never overflow.
def times(a, b):
    """Product of two polynomials modulo x^N + 1."""
    full = np.convolve(a, b)
    return full[:N] - np.append(full[N:], 0)


def constant(m):
    return np.array([m] + [0] * (N - 1), dtype=object)


def centred(a):
    return (a + q // 2) % q - q // 2


def rescale(a):
    """Multiply by t/q and round to the nearest integer."""
    return (2 * t * a + q) // (2 * q)


def random_poly():
    return np.array([int.from_bytes(rng.bytes(32), "little") % q for _ in range(N)], dtype=object)


def encrypt_scaled(m):
    """(c0, c1) with c0 + c1 * key = m + small noise."""
    mask = random_poly()
    noise = np.array([int(v) for v in np.rint(rng.normal(0, NOISE, N))], dtype=object)
    return (m - times(mask, key) + noise) % q, mask


def encrypt(m):
    return encrypt_scaled(constant(STEP * (m % t)))


def open_with_key(c):
    return (c[0] + times(c[1], key)) % q


def decrypt(c):
    return int(rescale(open_with_key(c)[0]) % t)


def add(c, d):
    return (c[0] + d[0]) % q, (c[1] + d[1]) % q


def multiply(c, d):
    (a0, a1), (b0, b1) = [centred(p) for p in c], [centred(p) for p in d]
    r0 = rescale(times(a0, b0)) % q
    r1 = rescale(times(a0, b1) + times(a1, b0)) % q
    r2 = rescale(times(a1, b1)) % q                # belongs to key * key ...
    for k0, k1 in switching_keys:                  # ... and is moved back to (r0, r1), digit by digit
        digit = r2 % 2**DIGIT
        r2 = r2 // 2**DIGIT
        r0, r1 = (r0 + times(digit, k0)) % q, (r1 + times(digit, k1)) % q
    return r0, r1


def refresh(c):
    """A cheat: real bootstrapping does this without the key."""
    return encrypt(decrypt(c))


key = np.array([int(v) for v in rng.integers(-1, 2, N)], dtype=object)
switching_keys = [encrypt_scaled(times(key, key) * 2**i) for i in range(0, Q_BITS, DIGIT)]


def run(program):
    """Run a list of operations. Returns for every step: noise in bits, decrypted number, true number."""
    c, truth, steps = encrypt(X), X % t, []
    for operation in ["encrypt", *program]:
        if operation == "+":
            c, truth = add(c, encrypt(X)), (truth + X) % t
        elif operation == "*":
            c, truth = multiply(c, encrypt(X)), truth * X % t
        elif operation == "square":
            c, truth = multiply(c, c), truth**2 % t
        elif operation == "refresh":
            c = refresh(c)
        noise = centred(open_with_key(c) - constant(STEP * truth))
        steps.append((math.log2(max(1, max(abs(noise)))), decrypt(c), truth))
    return steps


programs = {
    "x⁸ by seven multiplications": ["*"] * 7,
    "x⁸ by three squarings": ["square"] * 3,
    "x⁸ with a refresh after every two": ["*", "*", "refresh"] * 3 + ["*"],
    "x added 24 times": ["+"] * 24,
}

# --- secret sharing: three pieces that add up to the secret on a clock with 360 places -----------
secrets = np.array([10 * X, 75, 110])              # three clinics
first_two = rng.integers(0, 360, (3, 2))
pieces = np.c_[first_two, (secrets - first_two.sum(axis=1)) % 360]
server_totals = pieces.sum(axis=0) % 360           # each server adds up what it holds
repeats = rng.integers(0, 360, (4000, 2))
repeats = np.c_[repeats, (secrets[0] - repeats.sum(axis=1)) % 360]
seen = repeats[:, :COLLUDING].sum(axis=1) % 360

# --- draw ---------------------------------------------------------------
fig, (left, middle, right) = plt.subplots(1, 3, figsize=(10.5, 3.9), width_ratios=[1.5, 0.9, 1],
                                          layout="constrained")
limit = Q_BITS - T_BITS - 1
for (name, program), color in zip(programs.items(), ["C3", "C6", "C5", "C2"]):
    steps = run(program)
    bits, got, truth = zip(*steps)
    left.plot(bits, "o-", color=color, ms=4, label=name)
    wrong = [i for i, (_, g, m) in enumerate(steps) if g != m]
    left.plot(wrong, [bits[i] for i in wrong], "x", color="k", ms=8)
    print(f"{name:<36} decrypted {got[-1]:>4}, true {truth[-1]:>4}, noise {bits[-1]:.1f} of {limit} bits")
left.axhline(limit, color="C7", label="limit: half a sector")
left.set(title="noise (crosses: wrong answer)", xlabel="operations", ylabel="bits", xlim=(-0.5, 12.5),
         ylim=(0, 1.75 * limit))
left.legend(fontsize=8, loc="upper right")

c = encrypt(X)
for values, color, label in [(c[0], "C0", "without the key"), (open_with_key(c), "k", "with the key")]:
    middle.plot([v / q for v in centred(values)], range(N), "o", color=color, ms=4, label=label)
middle.set(title="one fresh ciphertext", xlabel="position on the clock (turns)",
           ylabel="coefficient (0 = message)", xlim=(-0.55, 0.55), ylim=(-1, 42))
middle.legend(fontsize=8, loc="upper right")

right.hist((seen + 5) % 360 - 5, bins=np.arange(-5, 361, 10), weights=np.full(4000, 1 / 4000))
right.axvline(secrets[0], color="C7", ls="--", label="clinic A's number")
right.set(title=f"what {COLLUDING} of 3 servers see", xlabel="sum of their pieces",
          ylabel="share of 4,000 repeats")
right.legend(fontsize=8, loc="lower right")

print(f"message {T_BITS} bits, ciphertext {2 * N * Q_BITS:,} bits")
print(f"secret sharing: server totals {server_totals} add up to {server_totals.sum() % 360}; "
      f"true total {secrets.sum()}")
plt.show()
