"""Prediction-powered inference: a few gold labels correct many cheap predictions.

Simulates the page's toy (70% of a chatbot's answers are correct, a yes/no judge grades them) and compares the
classical interval (labels only), the naive one (predictions only), PPI and PPI++ over 1000 repeated studies.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
N_LABELLED = 100      # gold labels n, 20 .. 1000
N_UNLABELLED = 5000   # predictions only N, 100 .. 20000
ACCURACY = 0.90       # judge accuracy, 0.6 .. 0.99
BIAS = 0.05           # judge's share of "correct" minus the truth, -0.15 .. 0.15 (capped at +-(1 - accuracy))
THETA = 0.7           # true share of correct answers
REPS = 1000
SEED = 1
Z = 1.96


def judge(acc, bias):
    """P(f=1 | Y=1) = s and P(f=1 | Y=0) = r with the given accuracy and bias."""
    b = np.clip(bias, acc - 1, 1 - acc)
    return b, (2 * THETA + acc + b - 1) / (2 * THETA), (1 + b - acc) / (2 * (1 - THETA))


def studies(rng, n, N, b, s, r, reps):
    """reps studies at once: labelled pairs (y, f) of shape (reps, n), and the count of f = 1 among N."""
    y = rng.random((reps, n)) < THETA
    f = rng.random((reps, n)) < np.where(y, s, r)
    m = rng.binomial(N, THETA + b, size=reps)
    return y.astype(float), f.astype(float), m


def intervals(y, f, m, N):
    """Estimate and standard error of the four methods, each of shape (reps,)."""
    n = y.shape[1]
    yb, fn, fN = y.mean(1), f.mean(1), m / N
    out = {"labels only": (yb, np.sqrt(yb * (1 - yb) / n)),
           "predictions only": (fN, np.sqrt(fN * (1 - fN) / N))}
    rect = f - y                                               # the model's error on each labelled item
    out["PPI"] = (fN - rect.mean(1), np.sqrt(fN * (1 - fN) / N + rect.var(1, ddof=1) / n))
    # PPI++: a control-variate weight lambda = Cov(Y, f) / ((1 + n/N) Var f), clipped to [0, 1]
    cov = ((y - yb[:, None]) * (f - fn[:, None])).sum(1) / (n - 1)
    fall = (f.sum(1) + m) / (n + N)
    lam = np.clip(cov / ((1 + n / N) * fall * (1 - fall)), 0, 1)
    resid = y - lam[:, None] * f
    out["PPI++"] = (yb + lam * (fN - fn), np.sqrt(lam**2 * fN * (1 - fN) / N + resid.var(1, ddof=1) / n))
    return out, lam


rng = np.random.default_rng(SEED)
b, s, r = judge(ACCURACY, BIAS)
y, f, m = studies(rng, N_LABELLED, N_UNLABELLED, b, s, r, REPS)
res, lam = intervals(y, f, m, N_UNLABELLED)

# --- draw ---------------------------------------------------------------
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
names = list(res)
COL = ["C0", "C1", "C2", "C6"]                    # the page's colours; C7 (red) marks a miss
SHOW = 22
for k, name in enumerate(names):                  # the first SHOW studies, one block per method
    est, se = res[name]
    lo, hi = est - Z * se, est + Z * se
    for j in range(SHOW):
        hit = lo[j] <= THETA <= hi[j]
        ax.plot([lo[j], hi[j]], [-(k * (SHOW + 4) + j)] * 2, color=COL[k] if hit else "C7", lw=1.6)
ax.axvline(THETA, color="k", ls="--", lw=1)
ax.set_yticks([-(k * (SHOW + 4) + SHOW / 2) for k in range(4)], names)
ax.set(xlabel="95% intervals of repeated studies (red: misses the truth)", title=f"first {SHOW} of {REPS} studies")

cover = [np.mean(np.abs(res[k][0] - THETA) <= Z * res[k][1]) for k in names]
width = [np.mean(2 * Z * res[k][1]) for k in names]
bars = bx.bar(names, width, color=COL)
for rect_, c in zip(bars, cover):
    bx.text(rect_.get_x() + rect_.get_width() / 2, rect_.get_height(), f"covers {c:.1%}", ha="center", va="bottom")
bx.set(ylabel="mean width of the 95% interval", title=f"n = {N_LABELLED}, N = {N_UNLABELLED}, "
       f"accuracy {ACCURACY}, bias {b:+.2f}")

for k, c, w in zip(names, cover, width):
    print(f"{k:17s} coverage {c:6.1%}   mean width {w:.3f}")
print(f"labels worth (PPI++)  {N_LABELLED * (width[0] / width[3]) ** 2:.0f}")
print(f"mean lambda-hat       {lam.mean():.2f}")
plt.show()
