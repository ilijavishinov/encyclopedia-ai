"""xLSTM: exponential gates and a matrix memory.

Shows what a classic LSTM cell and the two xLSTM cells still hold of earlier tokens,
why a stabilizer is needed, and how many key-value pairs a matrix memory can recall.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
IMPORTANCE = 4.0         # input-gate score of the important tokens (the others have 0)
IMPORTANT = [4, 18]      # their positions
FORGET = 0.97            # forget gate; with exponential gates it may also be above 1
TOKENS = 36
KEY_SIZE = 16            # side of the mLSTM matrix memory
SEED = 2

score = np.zeros(TOKENS)
score[IMPORTANT] = IMPORTANCE


def shares(gate):
    """How much of the cell after token t comes from token j (each row sums to 1)."""
    age = np.arange(TOKENS)[:, None] - np.arange(TOKENS)
    w = np.where(age >= 0, gate * FORGET ** np.maximum(age, 0), 0)
    return w / w.sum(1, keepdims=True)


def normalizer(stabilize):
    """Runs the sLSTM normalizer n = f n + i in logs. Returns the natural log of n."""
    log_n, m, out = -np.inf, -np.inf, []
    for i in score:                                       # i is already the log of the gate exp(i)
        log_f = np.log(FORGET)
        if stabilize:                                     # shift both gates so that the larger one becomes 1
            m_new = max(log_f + m, i)
            log_f, i, m = log_f + m - m_new, i - m_new, m_new
        log_n = np.logaddexp(log_f + log_n, i)
        out.append(log_n)
    return np.array(out)


def recall(pairs, gate_score, rng, repeats=60, words=16):
    """Write key-value pairs into one matrix with exponential gates, then look all of them up."""
    hits = {True: [], False: []}
    for _ in range(repeats):
        def unit(n):                                  # n random keys or values of length 1
            a = rng.normal(size=(n, KEY_SIZE))
            return a / np.linalg.norm(a, axis=1, keepdims=True)
        keys, meaning = unit(pairs), unit(words)
        word, vip = rng.integers(0, words, pairs), rng.random(pairs) < 0.2
        gate = np.exp(np.where(vip, gate_score, 0))
        C = np.zeros((KEY_SIZE, KEY_SIZE))
        for g, k, v in zip(gate, keys, meaning[word]):
            C = C + g * np.outer(v, k)                # covariance update of the mLSTM (forget gate 1 here)
        found = (keys @ C.T @ meaning.T).argmax(1) == word
        for flag in hits:
            hits[flag] += list(found[vip == flag])
    return [np.mean(hits[flag]) if hits[flag] else np.nan for flag in (True, False)]


lstm = shares(1 / (1 + np.exp(-score)))
slstm = shares(np.exp(score))
fig, ax = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
for a, w, name in [(ax[0, 0], lstm, "classic LSTM (sigmoid gate)"),
                   (ax[0, 1], slstm, "sLSTM (exponential gate)")]:
    parts = [w[:, j] for j in IMPORTANT]
    a.stackplot(range(TOKENS), *parts, 1 - sum(parts), colors=["C0", "C1", "0.85"],
                labels=[f"important token {j}" for j in IMPORTANT] + ["all other tokens"])
    a.set(title=name, xlabel="token", ylabel="share of the cell's content", ylim=(0, 1), xlim=(0, TOKENS - 1))
    before = w[IMPORTANT[1] - 1, IMPORTANT[0]]
    print(f"{name:<30} share of token {IMPORTANT[0]} just before token {IMPORTANT[1]}: {before:.0%},"
          f"  share of token {IMPORTANT[1]} at the end: {w[-1, IMPORTANT[1]]:.0%}")
ax[0, 0].legend(loc="upper right")

raw, safe = normalizer(False) / np.log(10), normalizer(True) / np.log(10)
ax[1, 0].plot(raw, color="C1", label="plain")
ax[1, 0].plot(safe, color="C0", label="with stabilizer")
ax[1, 0].axhline(np.log10(65504), color="0.5", ls="--")
ax[1, 0].set(title="size of the running sum (dashed: 16-bit limit)", xlabel="token", ylabel="log10")
ax[1, 0].legend()
print(f"largest running sum: plain 10^{raw.max():.1f}, with stabilizer 10^{safe.max():.1f}")

rng, sizes = np.random.default_rng(SEED), [2, 4, 8, 16, 32, 64, 128]
gated = np.array([recall(n, IMPORTANCE, rng) for n in sizes])
flat = np.array([np.nanmean(recall(n, 0.0, rng)) for n in sizes])
ax[1, 1].plot(sizes, gated[:, 0], "o-", label="important pairs")
ax[1, 1].plot(sizes, gated[:, 1], "o-", label="other pairs")
ax[1, 1].plot(sizes, flat, "o--", color="0.5", label="all gates equal")
ax[1, 1].set(title=f"mLSTM: recall from one {KEY_SIZE} x {KEY_SIZE} matrix", xlabel="pairs stored",
             xscale="log", ylim=(0, 1.03))
ax[1, 1].set_xticks(sizes, sizes)
ax[1, 1].legend()
for n, (a, b), c in zip(sizes, gated, flat):
    print(f"{n:>4} pairs: important {a:.0%}, others {b:.0%}, all gates equal {c:.0%}")
plt.show()
