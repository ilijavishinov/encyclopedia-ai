"""Long context vs RAG: accuracy and cost as the collection grows.

A toy model: attention is a competition between the right passage and all others, search is a
noisy ranking. Compares the full prompt, a cached prompt, RAG, and "RAG first, all if needed".
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom, norm

# --- knobs (same as on the page) ---------------------------------------
N = 1000              # passages in the collection
K = 10                # passages retrieved by RAG
CAPACITY = 10**3.5    # passages in the prompt at which the model is right half of the time
SEARCH_QUALITY = 3.5  # score lead of the right passage, in standard deviations
MIDDLE = 1.2          # weakness for the middle of the prompt
QUESTIONS = 20        # questions asked before a cached prompt expires
TOKENS, PRICE, WINDOW = 250, 3e-6, 4000   # tokens per passage, dollars per token, passages that fit

x = np.linspace(0.005, 0.995, 100)                  # positions in the prompt, 0 = start, 1 = end
signal = np.exp(-MIDDLE * 4 * x * (1 - x))          # weaker in the middle


def read(n, capacity):
    """Chance of a right answer for every position of the right passage among n."""
    noise = (n - 1) / capacity * signal.mean()
    return signal / (signal + noise)


def recall(n, k):
    """Chance that fewer than k of the n - 1 other passages score higher than the right one."""
    if k >= n:
        return 1.0
    z = np.linspace(-5, 5, 201)
    p_higher = norm.sf(z + SEARCH_QUALITY)
    return np.trapezoid(binom.cdf(k - 1, n - 1, p_higher) * norm.pdf(z), z)


def compare(n):
    """(accuracy, dollars per question) of each approach; nan if the prompt is too long."""
    k, fits = min(n, K), n <= WINDOW
    found = recall(n, k)
    full = read(n, CAPACITY).mean() if fits else np.nan
    cost_full = n * TOKENS * PRICE if fits else np.nan
    cache = (1.25 + 0.1 * (QUESTIONS - 1)) / QUESTIONS       # write once, then read at a tenth of the price
    rag = found * read(k, CAPACITY / 5).mean()               # look-alikes confuse more: smaller capacity
    cost_rag = k * TOKENS * PRICE
    missed = 1 - found                                       # then "route" reads everything, if it fits
    return {"full prompt": (full, cost_full),
            "cached prompt": (full, cost_full * cache),
            "RAG": (rag, cost_rag),
            "route": (rag + missed * np.nan_to_num(full), cost_rag + missed * np.nan_to_num(cost_full)),
            "search finds it": (found, np.nan)}


# --- compute ------------------------------------------------------------
sizes = np.unique(np.logspace(1, 5, 80).round().astype(int))
curves = [compare(n) for n in sizes]
now = compare(N)

# --- draw ---------------------------------------------------------------
COLORS = {"full prompt": "C3", "cached prompt": "C6", "RAG": "C0", "route": "C2"}
fig, ax = plt.subplot_mosaic([["acc", "acc"], ["pos", "cost"]], figsize=(9, 7.5), layout="constrained")
for name, color in COLORS.items():
    accuracy, cost = np.array([c[name] for c in curves]).T
    if name != "cached prompt":                              # same answers as the full prompt
        ax["acc"].plot(sizes, accuracy, color=color, lw=2.2, label=name)
        ax["acc"].plot(N, now[name][0], "o", color=color)
    ax["cost"].plot(sizes, cost, color=color, lw=2, label=name)
ax["acc"].plot(sizes, [c["search finds it"][0] for c in curves], ":", color="C0", label="search finds it")
ax["acc"].axvspan(WINDOW, 1e5, color="0.6", alpha=0.15)
ax["acc"].text(WINDOW * 1.1, 0.95, "does not fit into the window", fontsize=9)
for key in ("acc", "cost"):
    ax[key].axvline(N, color="k", lw=1, ls="--")
    ax[key].set(xscale="log", xlabel="passages in the collection")
    ax[key].legend()
ax["acc"].set(ylabel="answers right", ylim=(0, 1.02), xlim=(10, 1e5))
ax["cost"].set(yscale="log", title="dollars per question")
n_read = min(N, WINDOW)
ax["pos"].plot(x, read(n_read, CAPACITY), color="C3", label=f"{n_read} passages")
ax["pos"].plot(x, read(min(N, K), CAPACITY / 5), color="C0", label=f"{min(N, K)} retrieved passages")
ax["pos"].set(title="lost in the middle", xlabel="position of the right passage (0 = start)",
              ylabel="answers right", ylim=(0, 1.02))
ax["pos"].legend(loc="lower center")

print(f"{N} passages = {N * TOKENS:,} tokens, search finds the right one: {now['search finds it'][0]:.1%}")
for name in COLORS:
    accuracy, cost = now[name]
    print(f"{name:<15} right {accuracy:6.1%}   {1000 * cost:8.2f} dollars per 1,000 questions")
plt.show()
