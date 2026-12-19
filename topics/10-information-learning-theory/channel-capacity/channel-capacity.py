"""Channel capacity & the noisy channel theorem.

Sends a small picture through a channel that flips bits, protected by
repetition, a Hamming code or a polar code, and compares all of them with
Shannon's limit.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom

# --- knobs (same as on the page) ---------------------------------------
P = 0.06         # probability that the channel flips a bit
RATE = 0.5       # polar code: message bits per transmitted bit
N = 2048         # polar code: block length, a power of 2
REPEAT = 3       # repetition code: copies of every bit (odd)
MAX_CURVE = 40   # polar blocks simulated per rate
SEED = 2

rng = np.random.default_rng(SEED)


def entropy2(q):
    q = np.clip(q, 1e-15, 1 - 1e-15)
    return -q * np.log2(q) - (1 - q) * np.log2(1 - q)


def channel(bits):
    return bits ^ (rng.random(bits.shape) < P)


# --- Hamming (7,4): the check result spells out which bit is wrong ------
COLUMN = np.array([3, 5, 6, 7, 1, 2, 4])                  # label of each position; the first four carry data
CHECKS = np.array([(COLUMN >> k) & 1 for k in range(3)])  # 3 parity checks


def hamming_fix(received):
    syndrome = (received @ CHECKS.T % 2) @ [1, 2, 4]
    return received ^ (COLUMN == syndrome[:, None])


def hamming_error_rate():
    patterns = (np.arange(128)[:, None] >> np.arange(7)) & 1
    flips = patterns.sum(1)
    return (P**flips * (1 - P) ** (7 - flips)) @ hamming_fix(patterns)[:, :4].mean(1)


# --- polar code ---------------------------------------------------------
def phi(m):
    """1 - E[tanh(L/2)] for a log-likelihood ratio L ~ N(m, 2m): 1 = useless, 0 = perfect (standard fit)."""
    m = np.maximum(m, 1e-12)
    small = np.exp(np.minimum(0, 0.0218 - 0.4527 * m**0.86))
    return np.where(m < 10, small, np.sqrt(np.pi / m) * np.exp(-m / 4) * (1 - 10 / (7 * np.maximum(m, 10))))


def bit_order():
    """Positions from most to least reliable: pairing makes one of two positions worse, the other better."""
    z = np.linspace(-6, 6, 301)
    weight = np.exp(-z**2 / 2) / np.exp(-z**2 / 2).sum()
    capacity = lambda m: 1 - weight @ np.logaddexp2(0, -(m + np.sqrt(2 * m) * z) / np.log(2))
    grid = np.geomspace(1e-6, 80, 500)                    # Gaussian channel with the same capacity as ours
    mean = np.array([np.interp(1 - entropy2(P), [capacity(m) for m in grid], grid)])
    table = np.r_[0, np.geomspace(1e-4, 2000, 20000)]
    while len(mean) < N:
        f = phi(mean)
        worse = np.interp(-f * (2 - f), -phi(table), table)   # inverse of phi by table lookup
        mean = np.c_[worse, np.minimum(2 * mean, 2000)].ravel()
    return np.argsort(-mean, kind="stable")


def polar_encode(u):
    if u.shape[1] == 1:
        return u
    left, right = np.split(u, 2, axis=1)
    left, right = polar_encode(left), polar_encode(right)
    return np.hstack([left ^ right, right])


def polar_decode(llr, is_message):
    """Successive cancellation for a batch of blocks. Returns (decided bits, the same bits re-encoded)."""
    if llr.shape[1] == 1:
        u = (llr < 0) & is_message
        return u, u
    a, b = np.split(llr, 2, axis=1)
    half = a.shape[1]
    either = np.sign(a) * np.sign(b) * np.minimum(abs(a), abs(b)) \
        + np.log1p(np.exp(-abs(a + b))) - np.log1p(np.exp(-abs(a - b)))
    u1, x1 = polar_decode(either, is_message[:half])
    u2, x2 = polar_decode(b + np.where(x1, -a, a), is_message[half:])   # x1 is known now: both copies help
    return np.hstack([u1, u2]), np.hstack([x1 ^ x2, x2])


def polar_send(message, rate):
    k = max(1, round(rate * N))
    places = rng.permutation(ORDER[:k])
    blocks = -(-len(message) // k)
    u = np.zeros((blocks, N), bool)
    filler = rng.random(blocks * k - len(message)) < 0.5
    u[:, places] = np.r_[message, filler].reshape(blocks, k)
    received = channel(polar_encode(u))
    decoded, _ = polar_decode(np.where(received, -1, 1) * np.log((1 - P) / P),
                              np.isin(np.arange(N), ORDER[:k]))
    return decoded[:, places].ravel()[:len(message)]


# --- compute ------------------------------------------------------------
ORDER = bit_order()
C = 1 - entropy2(P)
row, col = np.mgrid[:32, :32]
x, y = (col - 15.5) / 15.5, (15.5 - row) / 15.5
eyes = np.hypot(abs(x) - 0.35, (y - 0.3) * 0.8) < 0.14
mouth = (abs(np.hypot(x, y - 0.05) - 0.55) < 0.085) & (y < -0.12)
image = (np.hypot(x, y) < 0.97) & ~eyes & ~mouth

message = image.ravel()
copies = channel(np.repeat(message[:, None], REPEAT, axis=1))
hamming = message.reshape(-1, 4)
hamming = channel(np.hstack([hamming, hamming @ CHECKS[:, :4].T % 2 == 1]))
results = {
    "no code": (1, channel(message)),
    f"repeat {REPEAT} times": (1 / REPEAT, copies.sum(1) > REPEAT / 2),
    "Hamming (7,4)": (4 / 7, hamming_fix(hamming)[:, :4].ravel()),
    f"polar, N = {N}": (RATE, polar_send(message, RATE)),
}
rates, errors = np.arange(0.2, 0.96, 0.05), []
for r in rates:
    test = rng.random(min(MAX_CURVE * max(1, round(r * N)), 40000)) < 0.5
    errors.append(np.mean(polar_send(test, r) != test))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([list("abcd"), ["curve"] * 4], figsize=(9, 7), height_ratios=[1, 1.9],
                             layout="constrained")
for key, (name, (rate, out)) in zip("abcd", results.items()):
    wrong = out != message
    ax[key].imshow(np.where(wrong, 2, message).reshape(32, 32), cmap=plt.matplotlib.colors.ListedColormap(
        ["#eeeeee", "C0", "C7"]), vmin=0, vmax=2)
    ax[key].set(title=f"{name}\nrate {rate:.2f}, {wrong.sum()} wrong", xticks=[], yticks=[])
    ax[key].grid(False)
FLOOR = 1e-5
odd = np.arange(1, 10, 2)
repetition = binom.sf(odd // 2, odd, P)
ax["curve"].semilogy(1 / odd, repetition, "C1o:", label="repetition: 1, 3, 5, 7, 9 times")
ax["curve"].semilogy(4 / 7, hamming_error_rate(), "C2o", label="Hamming (7,4)")
ax["curve"].semilogy(rates, np.maximum(errors, FLOOR), "C0o-", ms=4,
                     label=f"polar, N = {N} (bottom = no errors seen)")
tolerated = np.geomspace(FLOOR / 2, 0.49, 400)
limit = np.minimum(C / (1 - entropy2(tolerated)), 2)
ax["curve"].plot(limit, tolerated, "C7--", label="Shannon limit")
ax["curve"].fill_betweenx(tolerated, limit, 2, color="C7", alpha=0.12)
ax["curve"].set(xlim=(0, 1.04), ylim=(FLOOR / 2, 1), xlabel="rate (message bits per transmitted bit)",
                ylabel="bit error rate")
ax["curve"].legend(loc="lower left")

print(f"capacity 1 - h(p)      {C:.3f} bits per use at p = {P}")
for name, (rate, out) in results.items():
    print(f"{name:<22} rate {rate:.3f}, {(out != message).sum():4d} of 1024 pixels wrong")
repetition_rate = binom.sf(REPEAT // 2, REPEAT, P)
print(f"long-run error rates   repetition {repetition_rate:.5f}, Hamming {hamming_error_rate():.5f}")
plt.show()
