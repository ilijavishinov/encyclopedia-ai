"""KV-cache compression & eviction.

Runs softmax attention over a toy sequence with a limited cache and compares four
rules for deleting tokens with the alternative of storing all of them coarsely.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
RULE = "h2o"               # window, stream (StreamingLLM), h2o, snap (SnapKV) or full
BUDGET = 40                # tokens kept in the cache
BITS = 16                  # 16 (no rounding), 8, 4 or 2 bits per stored number
ASK_FOR_NEEDLE = True      # does the question at the end need an early detail?
SEED = 1

LENGTH, PROMPT, QUESTION = 240, 160, 10       # tokens, prompt tokens, the last of them are the question
SINKS, NEEDLE = 2, slice(50, 54)
RULES = {"window": "only the last tokens", "stream": "StreamingLLM", "h2o": "H2O", "snap": "SnapKV"}


def make_sequence(rng, dim=32, value_dim=16):
    """Keys, queries and values with the structure that the papers found in real models."""
    directions = np.linalg.qr(rng.normal(size=(dim, 7)))[0].T
    sink, popular, ask, *topics = directions
    K, Q = rng.normal(0, 0.35, (LENGTH, dim)), rng.normal(0, 0.12, (LENGTH, dim))
    V = rng.normal(size=(LENGTH, value_dim))
    V[:SINKS] *= 0.05                                      # sinks carry almost no content
    topic = np.array(topics)[np.arange(LENGTH) // 30 % 4]
    candidates = np.setdiff1d(np.arange(SINKS, PROMPT - QUESTION), np.arange(LENGTH)[NEEDLE])
    stars = rng.choice(candidates, 8, replace=False)
    K += 1.6 * topic
    Q += topic + sink + popular                            # every token looks for these
    K[:SINKS] += 6 * sink
    K[stars] += 3.4 * popular
    K[NEEDLE] += 5 * ask
    if ASK_FOR_NEEDLE:
        Q[PROMPT - QUESTION:] += ask  # only the question and the answer look for the needle
    return K, Q, V


def rounded(X, bits, axis):
    """Store only 2**bits levels between the smallest and the largest value along the axis."""
    if bits >= 16:
        return X
    low, high = X.min(axis, keepdims=True), X.max(axis, keepdims=True)
    step = (high - low) / (2**bits - 1)
    return low + np.round((X - low) / step) * step


def run(rule, budget, bits):
    """Process the tokens one by one. Returns the attention weights (nan = not cached) and the outputs."""
    keys, values = rounded(K, bits, axis=0), rounded(V, bits, axis=1)    # one scale per channel / per token
    age = np.arange(LENGTH)[:, None] - np.arange(LENGTH)
    scores = Q @ keys.T - 0.012 * age                                    # slight preference for recent tokens
    weights, outputs = np.full((LENGTH, LENGTH), np.nan), np.zeros((LENGTH, V.shape[1]))
    received, kept, recent, chosen = np.zeros(LENGTH), np.zeros(LENGTH, bool), -(-budget // 2), None
    for t in range(LENGTH):
        kept[t] = True
        s = np.where(kept, scores[t], -np.inf)
        a = np.exp(s - s.max())
        a /= a.sum()
        outputs[t] = a @ values
        weights[t, kept] = a[kept]
        received += a
        too_many = kept.sum() > budget
        if rule == "window" and too_many:
            kept[:t - budget + 1] = False
        elif rule == "stream" and too_many:
            kept[4:t - budget + 5] = False
        elif rule == "h2o" and too_many:                   # among the older ones, drop the least attended
            old = np.flatnonzero(kept[:t - recent + 1])
            kept[old[received[old].argmin()]] = False
        elif rule == "snap" and t >= PROMPT - 1:           # nothing is deleted before the question was read
            if chosen is None:
                votes = np.nansum(weights[PROMPT - QUESTION:PROMPT, :PROMPT], axis=0)
                # keep neighbours too
                votes = np.maximum(votes, np.maximum(np.r_[0, votes[:-1]], np.r_[votes[1:], 0]))
                chosen = np.argsort(-votes)[:budget - recent]
            older = np.arange(LENGTH) <= t - recent
            older[chosen] = False
            kept[older] = False
    return weights, outputs


def error(outputs):
    """Average relative error while the answer is written. 1 = as wrong as an output of zero."""
    difference = np.linalg.norm(outputs - exact, axis=1) / np.linalg.norm(exact, axis=1)
    return difference[PROMPT:].mean()


# --- compute ------------------------------------------------------------
K, Q, V = make_sequence(np.random.default_rng(SEED))
full_weights, exact = run("full", LENGTH, 16)
budget = LENGTH if RULE == "full" else BUDGET
weights, outputs = run(RULE, budget, BITS)
budgets = np.array([8, 12, 16, 24, 32, 48, 64, 96, 128, 176, 240])
curves = {rule: [error(run(rule, b, 16)[1]) for b in budgets] for rule in RULES}
rounding = {bits: error(run("full", LENGTH, bits)[1]) for bits in (8, 4, 2)}

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 8.5), height_ratios=[1.5, 1], layout="constrained")
picture = np.where(np.isnan(weights), np.nan, 0.15 + np.sqrt(np.nan_to_num(weights)))
deleted = np.where(np.isnan(weights) & np.tri(LENGTH, dtype=bool), 1.0, np.nan)
top.imshow(deleted, cmap="Reds", vmin=0, vmax=8, interpolation="nearest", aspect="auto")
top.imshow(picture, cmap="Blues", vmin=0, vmax=0.7, interpolation="nearest", aspect="auto")
top.axhline(PROMPT, color="k", ls="--", lw=1)
top.text(LENGTH - 3, PROMPT - 3, "the prompt ends, the answer begins", ha="right", fontsize=9)
top.text(56, 45, "needle", fontsize=9, weight="bold")
top.set(title=f"cache of {budget} tokens, {RULES.get(RULE, 'keep all')}: attention (blue), deleted (pink)",
        xlabel="cached token", ylabel="time (token being processed)")
top.grid(False)
for (rule, name), color in zip(RULES.items(), ["C7", "C3", "C0", "C2"]):
    bottom.plot(budgets / LENGTH, curves[rule], color=color, lw=3 if rule == RULE else 1.8, label=name)
bottom.plot([b / 16 for b in rounding], list(rounding.values()), "C6o--",
            label="all tokens, fewer bits (8, 4, 2)")
bottom.plot(budget / LENGTH * BITS / 16, error(outputs), "ko", ms=11, mfc="none", mew=2, label="your setting")
bottom.set_xscale("log", base=2)
bottom.set_xticks([1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1], ["3%", "6%", "12.5%", "25%", "50%", "100%"])
bottom.set(xlabel="memory used (share of the full cache)", ylabel="output error", ylim=(0, None))
bottom.legend()

needle_now, needle_full = (np.nansum(w[PROMPT:, NEEDLE], axis=1).mean() for w in (weights, full_weights))
print(f"memory used               {budget / LENGTH * BITS / 16:.1%} of the full cache")
print(f"error of the output       {error(outputs):.0%}")
print(f"attention on the needle   {needle_now:.1%}, with the full cache {needle_full:.1%}")
for rule, name in RULES.items():
    print(f"{name:<22} with {BUDGET} tokens: error {error(run(rule, BUDGET, 16)[1]):.0%}")
print("all tokens, fewer bits  " + ", ".join(f"{bits} bits: {e:.0%}" for bits, e in rounding.items()))
plt.show()
