"""Differential Transformer: attention with noise cancelling.

One query looks for a needle among many distractors. Two attention maps see the same
background noise, only the first one sees the needle, and subtracting them removes the noise.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LAMBDA = 0.8              # 0 = standard attention
DISTRACTORS = 200         # tokens in the context
SIGNAL = 1.2              # extra strength of the needle in the first map
SHARED_NOISE = 1.0        # noise that both maps contain
INDEPENDENT_NOISE = 0.25  # noise that differs between the two maps
SEED = 8
CONTEXTS = 200            # random contexts for the bottom panel

needle = int(DISTRACTORS * 0.62)


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def attention_maps(rng):
    """Both maps A1 and A2 for one query. The scores stand in for Q K^T / sqrt(d)."""
    j = np.arange(DISTRACTORS)
    clump = 2.4 * np.exp(-(j - 0.25 * DISTRACTORS) ** 2 / (2 * (0.03 * DISTRACTORS) ** 2))
    background = SHARED_NOISE * (rng.normal(size=DISTRACTORS) + clump)   # a distracting passage + noise
    score1 = background + INDEPENDENT_NOISE * rng.normal(size=DISTRACTORS)
    score2 = background + INDEPENDENT_NOISE * rng.normal(size=DISTRACTORS)
    score1[needle] += SIGNAL + 2                                         # only map 1 looks for the needle
    return softmax(score1), softmax(score2)


def snr(weights):
    """Needle weight divided by the typical (root mean square) weight of the other tokens."""
    noise = np.delete(weights, needle, axis=-1)
    return abs(weights[..., needle]) / np.sqrt((noise**2).mean(-1))


# --- compute ------------------------------------------------------------
A1, A2 = attention_maps(np.random.default_rng(SEED))
D = A1 - LAMBDA * A2                     # differential attention

# the same for many random contexts and every lambda: how typical is this one?
lambdas = np.linspace(0, 1, 41)
maps = [attention_maps(np.random.default_rng(1000 + i)) for i in range(CONTEXTS)]
gain = np.array([[snr(a1 - lam * a2) / snr(a1) for lam in lambdas] for a1, a2 in maps])
needle_weight = np.array([a1[needle] for a1, _ in maps])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(4, 1, figsize=(9, 9), height_ratios=[1, 1, 1, 1.3], layout="constrained")
for a, weights, color, title in [
        (ax[0], A1, "C0", "A₁ = softmax(Q₁K₁ᵀ/√d): signal + noise"),
        (ax[1], A2, "C2", "A₂ = softmax(Q₂K₂ᵀ/√d): mostly the same noise"),
        (ax[2], D, "C3", f"A₁ − λA₂ with λ = {LAMBDA}: weights can be negative")]:
    bars = a.bar(np.arange(DISTRACTORS), weights, 0.9, color=color)
    bars[needle].set_color("C1")
    a.axhline(0, color="0.6", lw=0.8)
    a.text(needle + 2, 0.88, "needle", transform=a.get_xaxis_transform(), color="C1", weight="bold")
    a.set(title=title, ylabel="weight", xlim=(-1, DISTRACTORS))
ax[2].set_xlabel("token position")

low, middle, high = np.percentile(gain, [25, 50, 75], axis=0)
ax[3].fill_between(lambdas, low, high, color="C0", alpha=0.2,
                   label=f"middle half of {CONTEXTS} random contexts")
ax[3].plot(lambdas, middle, "C0", label="median")
ax[3].plot(lambdas, [snr(A1 - lam * A2) / snr(A1) for lam in lambdas], "C1--", label="the context above")
ax[3].axvline(LAMBDA, color="k", lw=1)
ax[3].set(title="gain in signal-to-noise ratio", xlabel="λ (0 = standard attention)",
          ylabel="SNR / standard SNR")
ax[3].legend(loc="upper left")

print(f"needle weight, standard attention      {A1[needle]:.1%}")
print(f"needle share of |weight|, differential {abs(D[needle]) / abs(D).sum():.1%}")
print(f"SNR standard                           {snr(A1):.1f}")
print(f"SNR differential                       {snr(D):.1f}")
print(f"SNR gain                               {snr(D) / snr(A1):.2f}x")
q = np.percentile(needle_weight, [25, 75])
g = np.percentile([snr(a1 - LAMBDA * a2) / snr(a1) for a1, a2 in maps], [25, 75])
print(f"middle half of {CONTEXTS} contexts: needle weight {q[0]:.1%} to {q[1]:.1%}, "
      f"gain {g[0]:.1f}x to {g[1]:.1f}x")
plt.show()
