"""Long-context training: how much of a fixed computing budget should go into long texts?

Trains a one-layer "note finder" (attention with a learned score) on short and
long texts. Costs are those of an 8-billion-parameter transformer.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SHARES = [0, .05, .1, .2, .4, 1]   # shares of the tokens read at longer lengths
STAGES = False        # False: one jump to the full length, True: doubling stage by stage
SHORT = 8192          # tokens per text at the start (2048 to 32768)
FULL = 131072         # full length (32768 to 131072)
BUDGET = 1000         # computing budget, in batches of 8k-token texts (the page: 250 to 2000)
SEED = 1

NOTE = 512            # one "note" stands for 512 tokens
DIM, ANSWERS, BATCH = 16, 16, 32
short, full = SHORT // NOTE, FULL // NOTE
distance = np.arange(1, full + 1)
bucket = np.floor(np.log2(distance)).astype(int)             # distances 1, 2-3, 4-7, ... share one score


def cost(notes):
    """FLOPs per token, 6N + 12 * layers * width * length, in units of 6N."""
    return 1 + 12 * 32 * 4096 * NOTE * notes / (6 * 8e9)


def texts(rng, count, notes, needed):
    """Random notes (key + answer) and a question that resembles the key of one note."""
    keys = rng.standard_normal((count, notes, DIM), dtype=np.float32) / 4
    answers = rng.integers(0, ANSWERS, (count, notes))
    rows = np.arange(count)
    question = keys[rows, needed - 1] + .3 * rng.standard_normal((count, DIM), dtype=np.float32) / 4
    right = answers == answers[rows, needed - 1][:, None]
    return keys, question, right


def attend(model, keys, question):
    W, trust = model
    score = np.einsum("bnd,bd->bn", keys, question @ W) + trust[bucket[:keys.shape[1]]]
    w = np.exp(score - score.max(1, keepdims=True))
    return w / w.sum(1, keepdims=True)


def train(share, stages):
    """Spend the whole budget: first short texts, then the given share of tokens on longer ones."""
    longer = [full] if not stages else [short * 2**i for i in range(1, int(np.log2(full / short)) + 1)]
    plan = [(short, 1 - share)] + [(n, share / len(longer)) for n in longer]
    steps = int(BUDGET * cost(8192 // NOTE) / sum(p * cost(n) for n, p in plan))
    ends = np.cumsum([p for _, p in plan]) * steps
    rng = np.random.default_rng(SEED)
    model = [rng.normal(0, .05, (DIM, DIM)).astype(np.float32), np.zeros(9, np.float32)]
    mean, square = [0 * p for p in model], [0 * p for p in model]
    for k in range(steps):
        notes = plan[np.searchsorted(ends[:-1], k, side="right")][0]
        needed = np.minimum(notes, np.exp(rng.random(BATCH) * np.log(notes + 1)).astype(int))  # mostly near
        keys, question, right = texts(rng, BATCH, notes, needed)
        w = attend(model, keys, question)
        d = w * (1 - right / (w * right).sum(1, keepdims=True)) / BATCH      # slope of -log p(right answer)
        slopes = [question.T @ np.einsum("bn,bnd->bd", d, keys), np.bincount(bucket[:notes], d.sum(0), 9)]
        rate = .03 * min(1, (steps - k) / (.2 * steps) + .02)
        for p, g, m, s in zip(model, slopes, mean, square):                  # Adam
            m += .1 * (g - m)
            s += .001 * (g * g - s)
            p -= rate * m / (1 - .9 ** (k + 1)) / (np.sqrt(s / (1 - .999 ** (k + 1))) + 1e-8)
    return model, steps


def test(model, notes):
    """Probability of the right answer for every distance 1, 2, 4, ... in texts of this length."""
    rng, result = np.random.default_rng(99), []
    for t in 2 ** np.arange(int(np.log2(notes)) + 1):
        keys, question, right = texts(rng, 80, notes, np.full(80, t))
        result.append((attend(model, keys, question) * right).sum(1).mean())
    return np.array(result)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
print(f"a token costs {cost(full) / cost(short):.2f} times as much at {FULL} tokens as at {SHORT}")
print(" share long   tokens read   right in full-length texts   right in short texts")
long_score, short_score, reads = [], [], None
for share in SHARES:
    model, steps = train(share, STAGES)
    by_distance = test(model, full)
    long_score.append(by_distance.mean())
    short_score.append(test(model, short).mean())
    print(f"{share:>11.0%} {steps / BUDGET:>13.2f} {long_score[-1]:>28.0%} {short_score[-1]:>22.0%}")
    if share in (SHARES[0], SHARES[-1]) or share == SHARES[len(SHARES) // 2]:
        x = NOTE * 2.0 ** np.arange(len(by_distance)) / 1024
        ax2.semilogx(x, by_distance, "o-", ms=4, label=f"{share:.0%} of the tokens in longer texts")

pos = np.arange(len(SHARES))
ax1.plot(pos, long_score, "o-", color="C0", label="in texts of full length")
ax1.plot(pos, short_score, "o--", color="C2", label="in short texts")
ax1.set_xticks(pos, [f"{s:.0%}" for s in SHARES])
ax1.set(xlabel="share of the tokens read at longer lengths", ylabel="right answer", ylim=(0, 1),
        title="same computing budget, different schedules")
ax1.legend()
ax2.axhline(1 / ANSWERS, color="k", ls=":", lw=1, label="guessing")
ax2.set(xlabel="distance of the needed note (thousand tokens)", ylabel="right answer", ylim=(0, 1),
        title="full-length texts, by distance")
ax2.legend()
plt.show()
