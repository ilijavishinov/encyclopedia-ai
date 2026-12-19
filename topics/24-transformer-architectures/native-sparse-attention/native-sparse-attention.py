"""Native sparse attention (NSA) and DeepSeek sparse attention (DSA): skim cheaply, read little closely.

Simulated texts of 1,024 tokens hide 16 tokens that matter for the query. NSA scores averaged blocks and reads
the best blocks plus a window of recent tokens. DSA scores every token with a small, noisy index and reads the
best single tokens. How much of the true attention weight does each method capture?
"""
import numpy as np
import matplotlib.pyplot as plt

GROUP = 1             # try 4 or 16: the 16 important tokens stand in groups of this size
BLOCK = 32            # try 8 or 128: tokens per block in NSA
INDEX_SIZE = 8        # try 2 or 24: how many of the 24 key numbers the DSA index sees
BUDGET = 192          # tokens read closely in the example (one of BUDGETS)
TEXTS = 40
SEED = 0

TOKENS, KEY, IMPORTANT, WINDOW = 1024, 24, 16, 64
BUDGETS = [32, 64, 96, 128, 192, 256, 384, 512, 768]


def make_text(rng):
    """Keys of all tokens, the query, and the true attention weights."""
    query = rng.normal(size=KEY)
    query /= np.linalg.norm(query)
    keys, start = rng.normal(0, 0.8, (TOKENS, KEY)), 0
    while start < TOKENS:                                    # paragraphs share a topic
        length = rng.integers(30, 120)
        keys[start:start + length] += rng.normal(0, 0.45, KEY)
        start += length
    slots = rng.choice((TOKENS - WINDOW) // (GROUP + 2), IMPORTANT // GROUP, replace=False) * (GROUP + 2)
    important = (slots[:, None] + np.arange(GROUP)).ravel()
    keys[important] += 5.2 * query
    age = TOKENS - 1 - np.arange(TOKENS)
    score = 1.6 * keys @ query + 2.5 * np.exp(-age / 25)     # recent tokens count a little more
    weight = np.exp(score - score.max())
    return keys, query, weight / weight.sum(), important


def read_window(keys, query, budget, rng):
    return np.arange(TOKENS - budget, TOKENS), None


def read_nsa(keys, query, budget, rng):
    """Window of recent tokens, then whole blocks in the order of the score of their average key."""
    window = min(WINDOW, budget // 2)
    score = keys.reshape(-1, BLOCK, KEY).mean(1) @ query
    tokens = (np.argsort(-score)[:, None] * BLOCK + np.arange(BLOCK)).ravel()
    tokens = tokens[tokens < TOKENS - WINDOW][:budget - window]
    return np.append(tokens, np.arange(TOKENS - window, TOKENS)), np.repeat(score, BLOCK)


def read_dsa(keys, query, budget, rng):
    """Single tokens in the order of a cheap index score: part of the key, with noise for low precision."""
    rough = keys[:, :INDEX_SIZE] @ query[:INDEX_SIZE] * KEY / INDEX_SIZE
    score = np.maximum(0, rough + 0.25 * rng.normal(size=TOKENS))
    return np.argsort(-score)[:budget], score


METHODS = {"NSA: blocks": (read_nsa, "C0"), "DSA: single tokens": (read_dsa, "C2"),
           "window only": (read_window, "C1")}
rng = np.random.default_rng(SEED)
texts = [make_text(rng) for _ in range(TEXTS)]
captured = {name: [np.mean([w[read(k, q, b, rng)[0]].sum() for k, q, w, _ in texts]) for b in BUDGETS]
            for name, (read, _) in METHODS.items()}
print(f"attention weight captured, important tokens in groups of {GROUP}")
print("tokens read        ", "".join(f"{b:6}" for b in BUDGETS))
for name, values in captured.items():
    print(f"{name:19}", "".join(f"{v:6.0%}" for v in values))

fig = plt.figure(figsize=(12, 7), layout="constrained")
ax = fig.subplot_mosaic([["nsa", "nsa"], ["dsa", "dsa"], ["share", "work"]], height_ratios=[1, 1, 1.5])
keys, query, weight, important = texts[0]
for panel, name in (("nsa", "NSA: blocks"), ("dsa", "DSA: single tokens")):
    read, color = METHODS[name]
    tokens = read(keys, query, BUDGET, rng)[0]
    seen = np.isin(np.arange(TOKENS), tokens)
    a = ax[panel]
    a.vlines(np.flatnonzero(seen), -0.15 * weight.max(), -0.03 * weight.max(), color=color, lw=0.8)
    for mask, c, label in ((seen, color, "read closely"), (~seen, "C3", "missed")):
        a.vlines(np.flatnonzero(mask), 0, weight[mask], color=c, lw=2, label=label)
    a.set(title=f"{name}: {BUDGET} tokens capture {weight[seen].sum():.0%} of the weight in this text",
          ylabel="true attention", xlim=(0, TOKENS))
    a.legend(loc="upper left")
for name, values in captured.items():
    ax["share"].plot(BUDGETS, values, "o-", color=METHODS[name][1], label=name)
ax["share"].set_xscale("log", base=2)
ax["share"].set(title=f"weight captured, average of {TEXTS} texts", xlabel="tokens read closely",
                ylim=(0, 1.03))
ax["share"].legend()
length = np.logspace(3, 6, 100)
work = {"full attention": (length, "C3", "--"),                # settings of the papers
        "NSA: 512 window + 16 x 64 selected + n/16 summaries": (
            np.minimum(length, 512) + np.minimum(length, 1024) + length / 16, "C0", "-"),
        "DSA: 2,048 selected + index (assumed 1/40 of full cost)": (
            np.minimum(length, 2048) + length / 40, "C2", "-")}
for name, (values, color, style) in work.items():
    ax["work"].loglog(length, values, style, color=color, label=name)
ax["work"].set(title="work per new token (key comparisons)", xlabel="length of the text n")
ax["work"].legend(fontsize=8)
plt.show()
