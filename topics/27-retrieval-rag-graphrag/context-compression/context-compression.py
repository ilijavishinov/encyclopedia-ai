"""Context compression & ordering: four ways to shrink 20 retrieved passages, and where the answer lands.

Every method scores tokens, a budget keeps the best ones, and a toy answer model turns "how many key tokens
survived, where they sit in the prompt and how long the prompt is" into a chance of a correct answer.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
RATIO = 4             # compression ratio shown in the right panel: 1, 1.5, 2, 3, 4, 6, 8, 10, 15, 20
ORDER = "rank"        # passage order in the prompt: "rank", "reversed", "ends", "random"
MIDDLE = 0.4          # weakness for the middle m (0 ... 0.8)
RETRIEVER = 2.0       # retriever quality: score bonus of the answer passage (0.5 ... 3)
SEED = 8

N_P, TOK_P, SENT_LEN, N_Q, KEY = 20, 60, 15, 150, 6
N_T = N_P * TOK_P
RATIOS = [1, 1.5, 2, 3, 4, 6, 8, 10, 15, 20]
METHODS = {"truncate": "C3", "surprisal": "C1", "question-aware": "C0", "extract sentences": "C2"}
rng = np.random.default_rng(SEED)
passage = np.arange(N_T) // TOK_P
sentence = np.arange(N_T) // SENT_LEN


def ranks(score):
    """Rank of every token under a score (0 = kept first)."""
    r = np.empty(N_T, int)
    r[np.argsort(-score, kind="stable")] = np.arange(N_T)
    return r


def one_question():
    """Passage 0 holds the answer: 6 key tokens inside one of its 4 sentences."""
    ks = rng.integers(TOK_P // SENT_LEN)
    key = np.zeros(N_T, bool)
    key[ks * SENT_LEN + rng.choice(SENT_LEN, KEY, replace=False)] = True
    surprisal = rng.exponential(1, N_T) + 0.6 * key            # -log p under a small LM
    p_rel = rng.normal(size=N_P) + 2.0 * (np.arange(N_P) == 0)   # question-aware passage relevance
    s_rel = rng.normal(size=N_T // SENT_LEN) + np.where(np.arange(N_T // SENT_LEN) == ks, 2.5,
                                                         np.where(np.arange(N_T // SENT_LEN) < 4, 0.8, 0))
    ret = rng.normal(size=N_P) + RETRIEVER * (np.arange(N_P) == 0)
    order_by_ret = np.argsort(-ret)
    pos_in_ret = np.empty(N_P, int)
    pos_in_ret[order_by_ret] = np.arange(N_P)
    r = {"truncate": pos_in_ret[passage] * TOK_P + np.arange(N_T) % TOK_P,
         "surprisal": ranks(surprisal),
         "question-aware": ranks(surprisal + 1.0 * p_rel[passage] + 0.8 * key),
         "extract sentences": ranks(s_rel[sentence] - (np.arange(N_T) % SENT_LEN) * 1e-6)}
    if ORDER == "rank":
        order = order_by_ret
    elif ORDER == "reversed":
        order = order_by_ret[::-1]
    elif ORDER == "ends":                                       # best first, second best last, ...
        order = np.r_[order_by_ret[0::2], order_by_ret[1::2][::-1]]
    else:
        order = rng.permutation(N_P)
    return key, r, order


def accuracy(key, rank, order, m):
    prompt = np.concatenate([np.arange(p * TOK_P, (p + 1) * TOK_P) for p in order])
    kept = prompt[rank[prompt] < m]
    f = key[kept].sum() / KEY
    first = np.flatnonzero(key[kept])
    u = first[0] / max(1, len(kept) - 1) if len(first) else 0.5   # where the evidence sits, 0 = start
    return 0.05 + 0.95 * f**2 * (1 - MIDDLE * 4 * u * (1 - u)) * np.exp(-len(kept) / 4000), f, u


world = [one_question() for _ in range(N_Q)]
acc = {k: np.array([[accuracy(key, r[k], o, round(N_T / ratio))[0] for ratio in RATIOS]
                    for key, r, o in world]).mean(0) for k in METHODS}

fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
for k, c in METHODS.items():
    ax[0].plot(RATIOS, acc[k], "o-", color=c, label=k)
ax[0].axvline(RATIO, color="k", lw=0.8, ls=":")
ax[0].set(xscale="log", xticks=[1, 2, 4, 10, 20], xticklabels=["1×", "2×", "4×", "10×", "20×"],
          xlabel="compression ratio", ylabel="correct answers", ylim=(0, 1), title=f"order: {ORDER}")
ax[0].legend(fontsize=8)
key, r, order = world[0]
m = round(N_T / RATIO)
grid = np.full((N_P, TOK_P), 0.0)
for row, p in enumerate(order):
    t = np.arange(p * TOK_P, (p + 1) * TOK_P)
    grid[row] = np.where(key[t], 2 + (r["question-aware"][t] < m), (r["question-aware"][t] < m) * 1.0)
ax[1].imshow(grid, cmap="viridis", aspect="auto", interpolation="nearest")
ax[1].set(xlabel="token", ylabel="passage in prompt order",
          title=f"question 1, question-aware, {RATIO}×\n(dark = dropped, light = kept, yellow = kept key token)")
ax[1].grid(False)

i = RATIOS.index(RATIO)
print(f"tokens in prompt: {m} of {N_T}; no compression: {acc['truncate'][0]:.0%}")
print(f"at {RATIO}×: " + ", ".join(f"{k} {acc[k][i]:.0%}" for k in METHODS))
plt.show()
