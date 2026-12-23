"""E-values and anytime-valid inference: testing a coin by betting against it.

Simulates gamblers who bet against "the coin is fair", compares the false-alarm rate of their wealth (an e-process)
with a z-test that is checked after every flip, and builds a confidence sequence from one betting game per candidate.
"""
import matplotlib.pyplot as plt
import numpy as np
from math import erf, sqrt

# --- knobs (same as on the page) ---------------------------------------
P_HEADS = 0.55      # true probability of heads, 0.5 .. 0.7
STRATEGY = "adapt"  # "adapt" (lambda = 2 p_hat - 1 from past flips) or "fixed"
LAMBDA = 0.1        # fixed bet, 0.02 .. 0.5
ALPHA = 0.05        # reject when the wealth reaches 1 / ALPHA
T = 1000            # flips per stream
STREAMS = 2000
PEEK_FROM = 10      # the naive z-test is checked after every flip from here on
SEED = 1
M = np.linspace(0.01, 0.99, 197)   # candidate values for the confidence sequence


def bets(heads, n, m):
    """Bets on heads and on tails for candidate mean m, decided from the past flips only."""
    if STRATEGY == "fixed":
        return np.full_like(m * heads, LAMBDA, dtype=float), np.full_like(m * heads, LAMBDA, dtype=float)
    ph = (heads + 1) / (n + 2)                         # share of heads with one imaginary head and tail
    return np.clip((ph - m) / (1 - m), 0, 0.9), np.clip((m - ph) / m, 0, 0.9)


def log_hedged(a, b):
    """log of (K+ + K-) / 2 from the two log-wealths."""
    return np.logaddexp(a, b) - np.log(2)


def streams(p, n, rng, m=0.5):
    """Log-wealth paths of n gamblers (hedged bets against mean m) and the running number of heads."""
    x = (rng.random((n, T)) < p).astype(float)
    a = np.zeros(n); b = np.zeros(n); h = np.zeros(n)
    logk, heads = np.zeros((n, T + 1)), np.zeros((n, T + 1))
    for t in range(T):
        lp, lm = bets(h, t, m)
        a += np.log1p(lp * (x[:, t] - m) / m)          # half the money on heads
        b += np.log1p(-lm * (x[:, t] - m) / (1 - m))   # half on tails
        h += x[:, t]
        logk[:, t + 1], heads[:, t + 1] = log_hedged(a, b), h
    return logk, heads


def first_rejection(logk, heads):
    """First flip at which the e-process reaches 1/alpha, and at which the peeking z-test has p < alpha."""
    t = np.arange(T + 1)
    z_crit = next(z for z in np.arange(0, 6, 1e-4) if 1 - erf(z / sqrt(2)) <= ALPHA)   # two-sided normal quantile
    z = np.abs(heads - t / 2) / np.sqrt(np.maximum(t, 1) / 4)
    e_hit, z_hit = logk >= np.log(1 / ALPHA), (z >= z_crit) & (t >= PEEK_FROM)
    first = lambda hit: np.where(hit.any(1), hit.argmax(1), np.inf)
    return first(e_hit), first(z_hit), z_crit


rng = np.random.default_rng(SEED)
show_k, show_h = streams(P_HEADS, 30, rng)
null_k, null_h = streams(0.5, STREAMS, rng)
alt_k, alt_h = streams(P_HEADS, STREAMS, rng)
e0, z0, z_crit = first_rejection(null_k, null_h)
e1, _, _ = first_rejection(alt_k, alt_h)

# confidence sequence for one stream: one betting game per candidate m, run in parallel
x1 = (rng.random(T) < P_HEADS).astype(float)
a = np.zeros_like(M); b = np.zeros_like(M); h = 0.0
cs_lo, cs_hi, ci_lo, ci_hi = [], [], [], []
for t in range(T):
    lp, lm = bets(h, t, M)
    a += np.log1p(lp * (x1[t] - M) / M)
    b += np.log1p(-lm * (x1[t] - M) / (1 - M))
    h += x1[t]
    alive = M[log_hedged(a, b) < np.log(1 / ALPHA)]
    cs_lo.append(alive.min()); cs_hi.append(alive.max())
    xb = h / (t + 1); se = np.sqrt(max(xb * (1 - xb), 1e-9) / (t + 1))
    ci_lo.append(xb - z_crit * se); ci_hi.append(xb + z_crit * se)

# --- draw ---------------------------------------------------------------
fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
ax.plot(show_k[1:].T / np.log(10), color="0.6", lw=0.8)
ax.plot(show_k[0] / np.log(10), color="C0", lw=2, label="stream 1")
ax.axhline(np.log10(1 / ALPHA), color="C7", ls="--", label=f"1/alpha = {1 / ALPHA:.0f}")
ax.set(xlabel="flip t", ylabel="log10 wealth", title=f"30 gamblers, p = {P_HEADS}, {STRATEGY}")
ax.legend()
tt = np.arange(1, T + 1)
bx.fill_between(tt, cs_lo, cs_hi, color="C6", alpha=0.3, label="confidence sequence")
bx.plot(tt[PEEK_FROM:], ci_lo[PEEK_FROM:], color="C1", lw=1.2, label="fixed-sample interval")
bx.plot(tt[PEEK_FROM:], ci_hi[PEEK_FROM:], color="C1", lw=1.2)
bx.axhline(P_HEADS, color="C2", lw=2, label="true p")
bx.axhline(0.5, color="0.4", ls="--", lw=1)
bx.set(xlabel="flip t", ylabel="probability of heads", ylim=(0.3, 0.8), title="one stream")
bx.legend()
cum = lambda first: np.array([(first <= t).mean() for t in range(T + 1)])
cx.plot(cum(z0), color="C1", label="peeking z-test, fair coin")
cx.plot(cum(e0), color="C0", label="e-process, fair coin")
cx.plot(cum(e1), color="C2", label=f"e-process, p = {P_HEADS}")
cx.axhline(ALPHA, color="C7", ls=":", lw=1)
cx.set(xlabel="flips so far", ylabel="share of streams rejected", ylim=(0, 1), title=f"{STREAMS} streams")
cx.legend()

print(f"false alarms by flip {T}: peeking z-test {np.mean(z0 <= T):.1%}, e-process {np.mean(e0 <= T):.1%}")
stops = e1[e1 <= T]
print(f"rejections at p = {P_HEADS}: e-process {np.mean(e1 <= T):.1%}, "
      f"median stop {np.median(stops) if len(stops) else float('nan'):.0f}")
print(f"width at flip {T}: confidence sequence {cs_hi[-1] - cs_lo[-1] + 0.005:.3f}, "
      f"fixed-sample interval {ci_hi[-1] - ci_lo[-1]:.3f}")
plt.show()
