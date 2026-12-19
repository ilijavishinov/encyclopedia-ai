"""Membership inference & model inversion.

Trains 48 models on random halves of the same people, guesses who was in the training data
(loss attack and LiRA), and draws a face using nothing but a classifier's weights.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
TRAINING_PEOPLE = 80
WEIGHT_NOISE = 0.0       # noise added to the trained weights (a simple defence)
FALSE_ALARMS = 0.01      # false alarms the attacker accepts
SEED = 1
INPUTS, MODELS = 40, 48

rng = np.random.default_rng(SEED)

# --- 48 models, each trained on a random half of the people ---------------
people = 2 * TRAINING_PEOPLE
true_weights = rng.normal(size=INPUTS)
true_weights /= np.linalg.norm(true_weights)
unusual = np.exp(0.5 * rng.normal(size=people))          # some people are far from average
X = rng.normal(size=(people, INPUTS)) * unusual[:, None]
y = np.where(rng.random(people) < 1 / (1 + np.exp(-3 * X @ true_weights)), 1, -1)

member = np.zeros((MODELS, people), bool)
confidence = np.zeros((MODELS, people))                  # y * prediction: 1 means "fits the label exactly"
for m in range(MODELS):
    member[m, rng.permutation(people)[:TRAINING_PEOPLE]] = True
    A, b = X[member[m]], y[member[m]]
    weights = np.linalg.solve(A.T @ A + 5 * np.eye(INPUTS), A.T @ b)     # ridge regression
    confidence[m] = y * (X @ (weights + WEIGHT_NOISE * rng.normal(size=INPUTS)))

# --- attack 1: small loss means member -----------------------------------
loss_score = -(1 - confidence)**2

# --- attack 2: LiRA. Every model is the victim once, the other 47 are the shadow models ---
lira_score = np.zeros_like(confidence)
for victim in range(MODELS):
    others = np.arange(MODELS) != victim
    log_p = []
    for group in (member[others], ~member[others]):      # shadow models with / without each person
        c = np.where(group, confidence[others], np.nan)
        log_p.append(norm.logpdf(confidence[victim], np.nanmean(c, axis=0), np.nanstd(c, axis=0) + 1e-3))
    lira_score[victim] = log_p[0] - log_p[1]


def members_found(score, false_alarms):
    threshold = np.quantile(score[~member], 1 - false_alarms)
    return np.mean(score[member] > threshold)


# --- model inversion: faces of 20 x 20 pixels -----------------------------
SIZE = 20
FACES = [dict(width=.62, hair=-.45, shade=.2, eyes=.27, glasses=0, mouth=.28, smile=-.6, beard=0),
         dict(width=.70, hair=-.60, shade=.55, eyes=.30, glasses=1, mouth=.20, smile=0, beard=0),
         dict(width=.60, hair=-.50, shade=.1, eyes=.25, glasses=0, mouth=.22, smile=.3, beard=1),
         dict(width=.55, hair=-.30, shade=.3, eyes=.22, glasses=0, mouth=.25, smile=-.3, beard=0)]


def photo(f):
    """One noisy photo of person f: shifted a little, lit a little differently."""
    step = lambda d, k: 1 / (1 + np.exp(-k * d))
    row, col = (np.mgrid[0:SIZE, 0:SIZE] - 9.5) / 10
    x, y = col - rng.normal(0, .05), row - rng.normal(0, .05)
    head = step(1 - np.hypot(x / f["width"], (y - .05) / .85), 10)
    hair = step(1 - np.hypot(x / (f["width"] + .12), (y + .1) / .9), 10) * step(f["hair"] - y, 14)
    img = (.15 * (1 - head) + .85 * head) * (1 - hair) + f["shade"] * hair
    for eye in (-f["eyes"], f["eyes"]):
        img *= 1 - .8 * np.exp(-((x - eye) / .1)**2 - ((y + .1) / .08)**2)
        if f["glasses"]:
            img *= 1 - .8 * np.exp(-((np.hypot(x - eye, y + .1) - .24) / .06)**2)
    mouth = np.exp(-(x / f["mouth"])**4 - ((y - .5 - f["smile"] * x**2) / .06)**2)
    img *= (1 - .7 * mouth) * (1 - .6 * f["beard"] * step(y - .42, 14) * head * (1 - mouth))
    return np.clip(img + rng.normal(0, .1) * x + rng.normal(0, .06, x.shape), 0, 1).ravel()


photos = np.array([photo(f) for f in FACES for _ in range(12)])
owner = np.repeat(np.arange(4), 12)
W, bias = np.zeros((4, SIZE**2)), np.zeros(4)


def probabilities(v):
    z = (v - 0.5) @ W.T + bias
    return np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)


for _ in range(150):                                     # softmax regression
    error = (probabilities(photos) - np.eye(4)[owner]) / len(photos)
    W, bias = W - 0.2 * error.T @ (photos - 0.5), bias - 0.2 * error.sum(axis=0)


def invert(person, steps=150):
    """Change a grey image until the model is sure it sees this person. Uses the weights only."""
    v = np.full(SIZE**2, 0.5)
    for t in range(steps):
        gradient = W[person] - probabilities(v) @ W      # of log p(person) with respect to the pixels
        v = np.clip(v + 2 * gradient - 0.02 * (v - 0.5), 0, 1)
        if t % 10 == 0:                                  # a little smoothing
            g = v.reshape(SIZE, SIZE)
            around = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
            g[1:-1, 1:-1] = 0.6 * g[1:-1, 1:-1] + 0.1 * around
    return v


# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(10, 6.8), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1.1, 1])
hist, roc = top.subplots(1, 2)
for who, color, name in [(~member, "C0", "not in the training set"), (member, "C1", "in the training set")]:
    hist.hist(np.clip(lira_score[who], -6, 6), 60, (-6, 6), color=color, alpha=0.5, label=name)
hist.axvline(np.quantile(lira_score[~member], 1 - FALSE_ALARMS), color="k", label="attacker's threshold")
hist.set(title="LiRA: evidence that a person was in the data", xlabel="log likelihood ratio", yticks=[])
hist.legend()
rates = np.logspace(-3, 0, 60)
for score, color, name in [(loss_score, "C2", "loss attack"), (lira_score, "C6", "LiRA")]:
    roc.loglog(rates, [members_found(score, r) for r in rates], color=color, label=name)
roc.loglog(rates, rates, "--", color="0.5", lw=1, label="guessing")
roc.axvline(FALSE_ALARMS, color="0.5", lw=0.8)
roc.set(title="how many members are found", xlabel="false alarms", ylabel="members found", ylim=(1e-3, 1.2))
roc.legend()
axes = bottom.subplots(2, 4)
for k in range(4):
    for row, image in enumerate([photos[12 * k], invert(k)]):
        axes[row, k].imshow(image.reshape(SIZE, SIZE), cmap="gray", vmin=0, vmax=1)
        axes[row, k].set(xticks=[], yticks=[])
        source = ["a training photo", "drawn from the weights"][row]
        axes[row, k].set_title(f"person {k + 1}: {source}", fontsize=9)

print(f"accuracy on training people   {np.mean(confidence[member] > 0):.1%}")
print(f"accuracy on new people        {np.mean(confidence[~member] > 0):.1%}")
for name, score in [("loss attack", loss_score), ("LiRA", lira_score)]:
    found = members_found(score, FALSE_ALARMS)
    print(f"{name:<12}finds {found:>6.1%} of the members at {FALSE_ALARMS:.1%} false alarms")
plt.show()
