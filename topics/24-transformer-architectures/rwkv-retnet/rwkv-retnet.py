"""RWKV and RetNet: attention that folds into a recurrence.

Computes the same layer in three ways (all tokens at once, token by token, chunk by chunk),
checks that the results agree, and shows which past tokens each layer listens to.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MODEL = "RetNet"         # RetNet, RWKV
HALF_LIFE = 4.0          # tokens after which the weight of an old token has halved
CHUNK = 4                # chunk size of the chunkwise form
LOUD = {2: 3.0}          # token position: extra importance (added to its key score, RWKV only)
SEED = 3
WIDTH = 6

words = "the spy hid the code in a red book near the old mill".split()
n = len(words)
rng = np.random.default_rng(SEED)
embed = {w: rng.normal(size=WIDTH) for w in dict.fromkeys(words)}
x = np.array([embed[w] for w in words])
WQ, WK, WV = (rng.normal(0, WIDTH**-0.5, (WIDTH, WIDTH)) for _ in range(3))
fade = 0.5 ** (1 / HALF_LIFE)                              # multiplier per token
q, k, v = x @ WQ, x @ WK, x @ WV
age = np.arange(n)[:, None] - np.arange(n)


# --- RetNet: retention = (Q K' * decay) V ------------------------------
def retention_parallel():
    weights = q @ k.T * np.where(age >= 0, fade ** np.maximum(age, 0), 0)
    return weights @ v, weights


def retention_recurrent():
    state, out = np.zeros((WIDTH, WIDTH)), []
    for t in range(n):
        state = fade * state + np.outer(k[t], v[t])        # old notes fade, the new pair is added
        out.append(q[t] @ state)
    return np.array(out), state


def retention_chunkwise():
    state, out = np.zeros((WIDTH, WIDTH)), []
    for s in range(0, n, CHUNK):
        part = slice(s, min(s + CHUNK, n))
        size = part.stop - part.start
        near = np.arange(size)[:, None] - np.arange(size)
        inside = (q[part] @ k[part].T * np.where(near >= 0, fade ** np.maximum(near, 0), 0)) @ v[part]
        before = (q[part] @ state) * fade ** np.arange(1, size + 1)[:, None]
        out.append(inside + before)
        state = fade**size * state + (k[part] * fade ** np.arange(size - 1, -1, -1)[:, None]).T @ v[part]
    return np.vstack(out), state


# --- RWKV-4: a weighted average per channel, no query ------------------
score = k[:, 0] + np.array([LOUD.get(t, 0.0) for t in range(n)])     # importance of each token (one channel)


def wkv_parallel():
    w = np.where(age >= 0, np.exp(score) * fade ** np.maximum(age - 1, 0), 0)
    w /= w.sum(1, keepdims=True)
    return w @ v, w


def wkv_recurrent():
    top, bottom, out = np.zeros(WIDTH), 0.0, []
    for t in range(n):
        e = np.exp(score[t])
        out.append((top + e * v[t]) / (bottom + e))
        top, bottom = fade * top + e * v[t], fade * bottom + e       # numerator and denominator are the state
    return np.array(out), np.r_[top, bottom]


if MODEL == "RetNet":
    parallel, weights = retention_parallel()
    recurrent, state = retention_recurrent()
    chunked, _ = retention_chunkwise()
    print(f"largest difference, parallel vs recurrent   {abs(parallel - recurrent).max():.1e}")
    print(f"largest difference, parallel vs chunkwise   {abs(parallel - chunked).max():.1e}")
else:
    (parallel, weights), (recurrent, state) = wkv_parallel(), wkv_recurrent()
    print(f"largest difference, parallel vs recurrent   {abs(parallel - recurrent).max():.1e}")
print(f"numbers in the recurrent state              {state.size}, whatever the length")
print(f"fade factor per token                       {fade:.3f}")

fig, ax = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained", width_ratios=[1.1, 1, 1])
top = abs(weights).max()
ax[0].imshow(weights, cmap="RdBu_r", vmin=-top, vmax=top)
ax[0].set(title=f"{MODEL}, parallel form: weight of every past token", yticks=range(n), yticklabels=words)
ax[0].set_xticks(range(n), words, rotation=60)
ax[0].grid(False)
where = np.arange(WIDTH)
ax[1].bar(where - 0.2, parallel[-1], 0.38, label="parallel")
ax[1].bar(where + 0.2, recurrent[-1], 0.38, label="recurrent")
ax[1].set(title="output at the last token: two computations", xlabel="coordinate")
ax[1].legend()
length = np.arange(1, 2001)
ax[2].plot(length, length * 2, label="attention (cache grows)", color="C1")
ax[2].plot(length, np.full(len(length), 2.0 * WIDTH), label="recurrent form (fixed state)", color="C0")
ax[2].set(title="vectors touched to produce the next token", xlabel="tokens so far", yscale="log")
ax[2].legend()
plt.show()
