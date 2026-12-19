"""Linear attention: replace the softmax by a feature map and keep a running sum.

Approximates softmax attention with Performer random features or with elu + 1,
and runs the result as a recurrent network with a fixed-size state.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FEATURE_MAP = "performer"   # performer (random features) or elu (elu(x) + 1, no randomness)
LOG2_FEATURES = 4           # m = 2 ** LOG2_FEATURES random features, 1 to 10
SHARPNESS = 1.0             # multiplies queries and keys: larger = peakier softmax, 0.3 to 2.5
REPEATS = 6                 # draws of the random features averaged in the error curve
SEED = 5
N, D = 32, 4                # tokens, size of queries and keys

rng = np.random.default_rng(SEED)
m = 2**LOG2_FEATURES


def performer_map(n_features):
    """phi(x) = exp(w·x - |x|²/2) / sqrt(m) for random w. On average phi(q)·phi(k) = exp(q·k)."""
    W = rng.normal(size=(n_features, D))
    return lambda X: np.exp(X @ W.T - (X**2).sum(axis=1, keepdims=True) / 2) / np.sqrt(n_features)


def elu_map(X):
    return np.where(X > 0, X + 1, np.exp(np.minimum(X, 0)))


def causal_weights(similarity):
    """Keep the past only and make every row sum to 1."""
    w = np.tril(similarity)
    return w / w.sum(axis=1, keepdims=True)


def linear_attention(phi, Q, K, V):
    """The O(N) form: one state that is updated token by token. The N x N matrix is never built."""
    feature_q, feature_k = phi(Q), phi(K)
    S = np.zeros((feature_k.shape[1], V.shape[1]))     # sum of phi(k) v'
    z = np.zeros(feature_k.shape[1])                   # sum of phi(k)
    out = []
    for fq, fk, v in zip(feature_q, feature_k, V):
        S += np.outer(fk, v)
        z += fk
        out.append(fq @ S / (fq @ z))
    return np.array(out), S.size + z.size


def tv_error(A, B):
    """Total variation: the share of the attention that goes to the wrong tokens, averaged over rows."""
    return abs(A - B).sum(axis=1).mean() / 2


def entropy(A):
    return -(A * np.log(np.where(A > 0, A, 1))).sum(axis=1).mean()


# --- compute ------------------------------------------------------------
scale = SHARPNESS / D**0.25                            # on q and on k, so q·k is divided by sqrt(D)
Q, K = rng.normal(0, 0.8, (2, N, D)) * scale
V = rng.normal(size=(N, D))
exact = causal_weights(np.exp(Q @ K.T))
elu_weights = causal_weights(elu_map(Q) @ elu_map(K).T)

phi = performer_map(m) if FEATURE_MAP == "performer" else elu_map
approx = causal_weights(phi(Q) @ phi(K).T)             # only needed for the picture
out, state_size = linear_attention(phi, Q, K, V)

exponents = np.arange(1, 11)
curve = []
for e in exponents:
    maps = [performer_map(2**e) for _ in range(REPEATS)]
    curve.append(np.mean([tv_error(causal_weights(f(Q) @ f(K).T), exact) for f in maps]))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["exact", "approx"], ["error", "error"]], figsize=(9, 7.5),
                             height_ratios=[1.7, 1], layout="constrained")
name = f"Performer, m = {m}" if FEATURE_MAP == "performer" else "elu + 1"
for key, A, title in [("exact", exact, "exact softmax attention"),
                      ("approx", approx, f"linear attention ({name})")]:
    shown = np.ma.masked_where(np.triu(np.ones((N, N)), k=1) > 0, np.sqrt(A))    # sqrt shows small weights
    image = ax[key].imshow(shown, vmin=0, vmax=np.sqrt(exact.max()))
    image.cmap.set_bad("0.93")
    ax[key].set(title=title, xlabel="key", ylabel="query")
    ax[key].grid(False)
ax["error"].plot(exponents, curve, "o-", color="C0", label=f"Performer (mean of {REPEATS} draws)")
ax["error"].axhline(tv_error(elu_weights, exact), color="C3", ls="--", lw=2, label="elu + 1 (no m)")
if FEATURE_MAP == "performer":
    ax["error"].plot(LOG2_FEATURES, tv_error(approx, exact), "ko", ms=8, label="the draw shown above")
ax["error"].set_xticks(exponents, 2**exponents)
ax["error"].set(title="error of the attention weights", xlabel="random features m", ylabel="total variation",
                ylim=(0, None))
ax["error"].legend()

print(f"feature map               {name}")
print(f"total-variation error     {tv_error(approx, exact):.3f}")
print(f"  with elu + 1            {tv_error(elu_weights, exact):.3f}")
print(f"entropy exact / approx    {entropy(exact):.2f} / {entropy(approx):.2f} nats")
print(f"  equal weights would be  {np.log(np.arange(1, N + 1)).mean():.2f} nats")
print(f"state of the recurrence   {state_size} numbers, for any length")
print(f"recurrence = weights · V  largest difference {abs(out - approx @ V).max():.0e}")
plt.show()
