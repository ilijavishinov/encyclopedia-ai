"""Semantic caching & KV-cache reuse in RAG.

Part 1 simulates a stream of questions (paraphrases of popular intents, some with look-alike twins)
and a semantic cache with a similarity threshold. Part 2 is a time-to-first-token calculator for
reusing the KV caches of retrieved chunks.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TAU = 0.88              # similarity threshold of the cache, 0.7 to 1
SPREAD = 0.4            # how differently people phrase the same question, 0.2 to 0.8
LOOKALIKES = 0.2        # share of intents that have a look-alike twin with a different answer, 0 to 0.5
CHUNKS = 5              # retrieved chunks per prompt, 1 to 20
STORED_IN = "cpu"       # where chunk caches live: gpu, cpu, ssd
SEED = 17

DIM, INTENTS, QUESTIONS, TWIN_COS = 32, 600, 1500, 0.93

# --- part 1: the question stream ----------------------------------------
rng = np.random.default_rng(SEED)
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
centres = unit(rng.normal(size=(INTENTS, DIM)))
weights = 1 / (np.arange(INTENTS) + 3)                     # Zipf-like popularity
n_twins = round(LOOKALIKES * INTENTS)
if n_twins:
    base = (np.arange(n_twins) * (INTENTS // n_twins)) % INTENTS
    r = rng.normal(size=(n_twins, DIM))
    r = unit(r - (r * centres[base]).sum(1, keepdims=True) * centres[base])   # orthogonal direction
    centres = np.vstack([centres, TWIN_COS * centres[base] + np.sqrt(1 - TWIN_COS ** 2) * r])
    weights = np.append(weights, weights[base])
intent = rng.choice(len(centres), QUESTIONS, p=weights / weights.sum())
emb = unit(centres[intent] + SPREAD / np.sqrt(DIM) * rng.normal(size=(QUESTIONS, DIM)))

# the cache holds every earlier question with its correct answer: find the nearest earlier one
S = emb @ emb.T
S[np.triu_indices(QUESTIONS)] = -1
nearest = S.argmax(1)
sim = S.max(1)
same = intent[nearest] == intent
repeat = np.array([intent[i] in set(intent[:i]) for i in range(QUESTIONS)])
sim[0], same[0] = -1, False

taus = np.linspace(0.7, 1, 61)
hit = np.array([(sim >= t).mean() for t in taus])
wrong = np.array([((sim >= t) & ~same).mean() for t in taus])

# --- part 2: time to first token (a calculator, not a measurement) ------
SPEED, SYSTEM, CHUNK, QUESTION, RECOMPUTE = 10_000, 300, 512, 50, 0.15   # tokens/s, tokens, share
KV_BYTES = 2 * 32 * 8 * 128 * 2                     # Llama-3-8B-like: K and V, layers, kv heads, head size, 16 bit
BANDWIDTH = {"gpu": np.inf, "cpu": 25e9, "ssd": 5e9}[STORED_IN]
T = CHUNKS * CHUNK
load, q = T * KV_BYTES / BANDWIDTH, QUESTION / SPEED
ttft = {"full prefill": ((SYSTEM + T) / SPEED + q, 0), "prefix cache": (T / SPEED + q, 0),
        "reuse as-is": (q, load), "CacheBlend 15%": (RECOMPUTE * T / SPEED + q, max(0, load - RECOMPUTE * T / SPEED))}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
bins = np.linspace(0.5, 1, 51)
ax[0].hist([sim[1:][same[1:]], sim[1:][~same[1:]]], bins, stacked=True, color=["C2", "C7"],
           label=["nearest earlier question meant the same", "it was a different question"])
ax[0].axvline(TAU, color="k", ls="--")
ax[0].set(xlabel="similarity to the nearest earlier question", ylabel="questions")
ax[0].legend(fontsize=8, loc="upper left")
ax[1].plot(taus, hit, color="C0", lw=2.5, label="answered from cache")
ax[1].plot(taus, hit - wrong, color="C2", label="... correctly")
ax[1].plot(taus, wrong, color="C7", lw=2.5, label="... wrongly")
ax[1].axhline(repeat.mean(), color="0.6", ls="--", label="repeat questions (upper limit)")
ax[1].axvline(TAU, color="k", ls=":")
ax[1].set(xlabel="similarity threshold τ", ylabel="share of all questions", ylim=(0, 1))
ax[1].legend(fontsize=8)
names = list(ttft)
comp = np.array([ttft[n][0] for n in names]) * 1000
extra = np.array([ttft[n][1] for n in names]) * 1000
ax[2].bar(names, comp, color="C0", label="computing (prefill)")
bars = ax[2].bar(names, extra, bottom=comp, color="C4", label="loading, not hidden behind computing")
ax[2].bar_label(bars, labels=[f"{v:.0f} ms" for v in comp + extra])
ax[2].set(ylabel="time to first token (ms)", title=f"{CHUNKS} chunks, caches in {STORED_IN}")
ax[2].legend(fontsize=8)

print(f"repeat questions: {repeat.mean():.1%}")
print(f"τ = {TAU}: answered from cache {(sim >= TAU).mean():.1%}, wrongly {((sim >= TAU) & ~same).mean():.2%}")
print(f"KV cache of the chunks: {T * KV_BYTES / 2 ** 20:.0f} MiB")
for n in names:
    print(f"{n:<15} {sum(ttft[n]) * 1000:7.1f} ms")
plt.show()
