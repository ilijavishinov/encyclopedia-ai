"""Time-series foundation models: scaling, tokens and zero-shot forecasts.

Follows the Chronos recipe (scale, round to tokens, predict the next token, sample futures).
A look-up over a collection of artificial series stands in for the pretrained transformer.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FAMILY = "saw"                  # your series: wave, saw, pulse, swings
PRETRAINED_ON = "everything"    # waves, waves + swings, everything
COLLECTION = 400                # number of series in the training collection
HISTORY = 18                    # number of values that you have
BINS = 40                       # vocabulary size (real Chronos: 4096)
SEED = 3

HORIZON, MAX_HISTORY, LENGTH = 12, 48, 72
LIMIT, SIGMA2 = 3.2, 0.2        # tokens cover -3.2 ... 3.2; strictness of the comparison
MIX = {"waves": ["wave"], "waves + swings": ["wave", "swings"],
       "everything": ["wave", "swings", "saw", "pulse"]}


def make_series(rng, family, n):
    """One series with random cycle length, phase, level and size."""
    period, phase = 7 + 9 * rng.random(), rng.random()
    u = (np.arange(n) / period + phase) % 1
    if family == "wave":
        shape = 1.3 * np.exp((0.5 + 2 * rng.random()) * (np.cos(2 * np.pi * u) - 1))
    elif family == "saw":
        shape = 1.6 * u
    elif family == "pulse":
        shape = np.where(u < 0.2 + 0.4 * rng.random(), 1.2, 0)
    else:                       # an autoregression: swings without a fixed cycle
        a = [rng.normal()] * 2
        for _ in range(n):
            a.append(1.5 * a[-1] - 0.62 * a[-2] + 0.22 * rng.normal())
        shape = np.array(a[2:])
    return 20 * rng.normal() + np.exp(1.5 * rng.normal()) * (shape + 0.06 * rng.normal(size=n))


def tokenize(z):
    return np.clip(np.floor((z + LIMIT) / (2 * LIMIT) * BINS), 0, BINS - 1).astype(int)


def centre(token):
    return -LIMIT + (token + 0.5) * 2 * LIMIT / BINS


def scale(x):
    return x.mean(axis=-1, keepdims=True), np.maximum(x.std(axis=-1, keepdims=True), 1e-6)


def pretrain(length, per_series=24):
    """Store scaled, rounded windows of the collection together with the token that followed."""
    r = np.random.default_rng(5)
    starts = r.integers(LENGTH - length, size=(len(collection), per_series))
    cut = np.concatenate([x[s[:, None] + np.arange(length + 1)] for x, s in zip(collection, starts)])
    mean, sd = scale(cut[:, :-1])
    tokens = tokenize((cut - mean) / sd)
    return centre(tokens[:, :-1]), tokens[:, -1]


def next_token_probabilities(memory, histories):
    """The 'model': similar stored windows vote for the next token (same form as an attention layer)."""
    keys, following = memory
    mean, sd = scale(histories)
    query = centre(tokenize((histories - mean) / sd))
    distance = (query**2).sum(1)[:, None] + (keys**2).sum(1) - 2 * query @ keys.T
    weight = np.exp(-(distance - distance.min(1, keepdims=True)) / (2 * SIGMA2))
    votes = np.array([np.bincount(following, w, BINS) for w in weight])
    return votes / votes.sum(1, keepdims=True), mean[:, 0], sd[:, 0]


def forecast(memory, histories, sample):
    """Predict one token, append it, repeat. Sampled tokens give possible futures, averages one path."""
    x, length = histories, histories.shape[1]
    for _ in range(HORIZON):
        p, mean, sd = next_token_probabilities(memory, x[:, -length:])
        if sample:
            z = centre((p.cumsum(1) < rng.random((len(p), 1))).sum(1).clip(max=BINS - 1))
        else:
            z = p @ centre(np.arange(BINS))
        x = np.column_stack([x, mean + sd * z])
    return x[:, length:]


def autoregression(x, ridge=2.0):
    """Classical alternative: fitted to this one short history only."""
    p, mean, sd = min(10, len(x) // 3), x.mean(), x.std()
    z = list((x - mean) / sd)
    X = np.array([z[t - p:t][::-1] for t in range(p, len(z))])
    coef = np.linalg.solve(X.T @ X + ridge * np.eye(p), X.T @ z[p:])
    for _ in range(HORIZON):
        z.append(np.clip(coef @ z[:-p - 1:-1], -5, 5))
    return mean + sd * np.array(z[len(x):])


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
mix = MIX[PRETRAINED_ON]
collection = [make_series(rng, mix[i % len(mix)], LENGTH) for i in range(COLLECTION)]
series = make_series(rng, FAMILY, MAX_HISTORY + HORIZON)
x, y = series[MAX_HISTORY - HISTORY:MAX_HISTORY], series[MAX_HISTORY:]

memory = pretrain(HISTORY)
probabilities, mean, sd = next_token_probabilities(memory, x[None])
futures = forecast(memory, np.repeat(x[None], 200, axis=0), sample=True)
low, median, high = np.quantile(futures, [0.1, 0.5, 0.9], axis=0)

lengths = [4, 6, 9, 12, 18, 24, 36]
tests = np.array([make_series(rng, FAMILY, MAX_HISTORY + HORIZON) for _ in range(100)])
past, truth, spread = tests[:, :MAX_HISTORY], tests[:, MAX_HISTORY:], tests.std(1, keepdims=True)
curves = {"zero-shot": [], "fitted autoregression": [], "last value": []}
for n in lengths:
    predictions = [forecast(pretrain(n), past[:, -n:], sample=False),
                   np.array([autoregression(h[-n:]) for h in past]), past[:, -1:]]
    for curve, p in zip(curves.values(), predictions):
        curve.append(np.mean(abs(p - truth) / spread))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["f", "f"], ["p", "e"]], figsize=(9, 6.5), layout="constrained")
before, after = np.arange(-HISTORY + 1, 1), np.arange(1, HORIZON + 1)
ax["f"].fill_between(after, low, high, color="C1", alpha=0.25, label="P10-P90")
ax["f"].plot(after, futures[:6].T, "C1", lw=0.7, alpha=0.5)
ax["f"].plot(before, x, "C0", label="your history")
tokens = tokenize((x - mean) / sd)
ax["f"].plot(before, mean + sd * centre(tokens), "C0o", ms=4, label="rounded to tokens")
ax["f"].plot(after, y, "k", label="what really happened")
ax["f"].plot(after, autoregression(x), "C3--", label="fitted autoregression")
ax["f"].plot(after, median, "C1", lw=2.5, label="zero-shot median")
ax["f"].set(title="tokens of the history: " + " ".join(map(str, tokens[-20:])), xlabel="steps from now")
ax["f"].legend(ncols=3, loc="upper left", fontsize=8)
ax["f"].set_ylim(top=ax["f"].get_ylim()[1] + 0.25 * np.ptp(series))
ax["p"].bar(np.arange(BINS), probabilities[0], color="C1")
ax["p"].axvline(tokenize((y[0] - mean) / sd)[0], color="k", ls="--", label="what really came")
ax["p"].set(title="probabilities for the next token", xlabel="token")
ax["p"].legend()
for (name, curve), style in zip(curves.items(), ["C1o-", "C3--", "C6:"]):
    ax["e"].plot(lengths, curve, style, label=name)
ax["e"].set(title="error on 100 new series", xlabel="length of the history", ylabel="mean error / spread")
ax["e"].set_ylim(bottom=0)
ax["e"].legend()

print("history length        " + "".join(f"{n:7d}" for n in lengths))
for name, curve in curves.items():
    print(f"{name:<22}" + "".join(f"{e:7.2f}" for e in curve))
print(f"inside P10-P90: {np.sum((y >= low) & (y <= high))} of {HORIZON}")
plt.show()
