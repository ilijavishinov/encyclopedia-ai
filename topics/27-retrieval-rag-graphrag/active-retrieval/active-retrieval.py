"""Active retrieval: look things up only when the model is unsure.

A simulated model writes long answers sentence by sentence. Before each sentence it drafts it and
checks its own confidence; below a threshold it retrieves first (as in FLARE). The script compares
that rule with retrieving at random, always, never, and with an oracle that knows what the model knows.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
THRESHOLD = 0.5     # retrieve when the draft's lowest token probability is below this (0 ... 1)
CALIBRATION = 2.0   # how well confidence tracks real knowledge (0 = pure noise ... 4)
RETRIEVER = 0.8     # chance that a retrieval brings a passage with the needed fact (0.3 ... 1)
KNOWN = 0.6         # share of the facts that the model knows by heart (0.2 ... 0.95)
MISLED = 0.3        # chance that a useless passage overrides a fact the model knew
SEED = 1

ANSWERS, SENTENCES = 400, 8
rng = np.random.default_rng(SEED)
# every sentence needs one fact; rare facts are less likely to be known (z = how common the fact is)
z = rng.normal(size=(ANSWERS, SENTENCES))
noise = rng.normal(size=(ANSWERS, SENTENCES))


def world(known, calib):
    lo, hi = -10.0, 10.0                                   # find the shift that makes KNOWN the average
    for _ in range(50):
        shift = (lo + hi) / 2
        lo, hi = (shift, hi) if np.mean(1 / (1 + np.exp(-(shift + 1.5 * z)))) < known else (lo, shift)
    knows = rng_u < 1 / (1 + np.exp(-(shift + 1.5 * z)))
    conf = 1 / (1 + np.exp(-(calib * (2 * knows - 1) + noise)))   # lowest token probability of the draft
    return knows, conf


def accuracy(knows, retrieve, r):
    """Expected share of correct sentences: a hit fixes the fact, a miss may mislead."""
    with_retrieval = r + (1 - r) * knows * (1 - MISLED)
    return np.where(retrieve, with_retrieval, knows).mean()


rng_u = rng.random((ANSWERS, SENTENCES))
knows, conf = world(KNOWN, CALIBRATION)
thresholds = np.linspace(0, 1, 101)
by_conf = [(SENTENCES * (conf < t).mean(), accuracy(knows, conf < t, RETRIEVER)) for t in thresholds]
rate = np.linspace(0, 1, 41)                       # random choice of the same number of sentences
by_chance = [(SENTENCES * f, (1 - f) * knows.mean() + f * accuracy(knows, np.ones_like(knows), RETRIEVER))
             for f in rate]
order = np.argsort(np.where(knows, 1, 0).ravel() + rng.random(knows.size) * 0.5)   # unknown facts first
oracle = []
for f in rate:
    pick = np.zeros(knows.size, bool)
    pick[order[:int(round(f * knows.size))]] = True
    oracle.append((SENTENCES * f, accuracy(knows, pick.reshape(knows.shape), RETRIEVER)))

ret_now = SENTENCES * (conf < THRESHOLD).mean()
acc_now = accuracy(knows, conf < THRESHOLD, RETRIEVER)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 1, figsize=(9, 7.5), height_ratios=[1, 1.4], layout="constrained")
show = 3 * SENTENCES                               # the first three answers, sentence by sentence
c, k = conf[:3].ravel(), knows[:3].ravel()
ax[0].bar(np.arange(show), c, color=np.where(k, "C2", "C7"), width=0.75)
ax[0].axhline(THRESHOLD, color="k", ls="--", lw=1)
ax[0].plot(np.flatnonzero(c < THRESHOLD), np.full((c < THRESHOLD).sum(), -0.06), "v", color="C0", ms=7)
for b in (SENTENCES - 0.5, 2 * SENTENCES - 0.5):
    ax[0].axvline(b, color="0.6", lw=1)
ax[0].set(xlabel="sentence (three answers of 8 sentences)", ylabel="draft confidence", ylim=(-0.12, 1.02),
          title="green: model knows the fact, red: it does not; triangles: retrieve first")

for (pts, lab, sty) in [(by_conf, "retrieve when unsure", "C0-"), (by_chance, "retrieve at random", "C1-"),
                        (oracle, "oracle (knows what the model knows)", "k:")]:
    x, y = np.array(pts).T
    ax[1].plot(x, y, sty, label=lab)
ax[1].plot(ret_now, acc_now, "o", ms=12, mfc="none", mec="C0", mew=2, label=f"threshold {THRESHOLD}")
ax[1].set(xlabel="retrievals per answer (of 8 sentences)", ylabel="share of correct sentences",
          xlim=(0, SENTENCES))
ax[1].legend(loc="lower right")

print(f"facts known by the model   {knows.mean():.3f}")
print(f"never retrieve             accuracy {knows.mean():.3f}")
always = accuracy(knows, np.ones_like(knows), RETRIEVER)
print(f"always retrieve            accuracy {always:.3f}  (8 retrievals)")
print(f"threshold {THRESHOLD:<17}accuracy {acc_now:.3f}  ({ret_now:.2f} retrievals per answer)")
best = max(by_conf, key=lambda p: p[1])
print(f"best threshold             accuracy {best[1]:.3f}  ({best[0]:.2f} retrievals per answer)")
plt.show()
