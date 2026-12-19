"""LLM calibration: does 80% confident mean 80% right?

Simulates four-option questions, reads the model's confidence in three ways, and measures
calibration (ECE, Brier), ranking (AUROC) and what abstaining on low confidence buys.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TEMPERATURE = 0.5     # post-training divides the logits by this (1 = pretrained model)
SOURCE = "token"      # token (answer probability), agreement (among samples), verbal ("I'm 90% sure")
SAMPLES = 5           # sampled answers per question, for "agreement" (2 to 20)
RECALIBRATE = False   # Platt scaling fitted on the first half of the questions
TAU = 0.7             # abstain below this confidence
QUESTIONS = 1000      # half for recalibration, half for testing
SEED = 4

rng = np.random.default_rng(SEED)


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def draw_options(p, n):
    """n random options per row of p: the first one whose cumulative probability passes u."""
    u = rng.random((len(p), n, 1))
    return np.minimum((u > np.cumsum(p, 1)[:, None, :]).sum(2), p.shape[1] - 1)


def confidence(p, answer):
    top = p.max(1)
    if SOURCE == "token":
        return top
    if SOURCE == "agreement":     # share of sampled answers equal to the greedy one
        return (draw_options(p, SAMPLES) == answer[:, None]).mean(1)
    said = 0.55 + 0.45 * np.sqrt(top) + rng.normal(0, 0.04, len(top))
    return np.clip(np.round(said * 20) / 20, 0.5, 1)              # people-friendly steps of 5%


def logit(c):
    c = np.clip(c, 1e-4, 1 - 1e-4)
    return np.log(c / (1 - c))


def fit_platt(c, right, steps=30):
    """Logistic regression of 'right' on logit(confidence), by Newton's method."""
    X, w = np.c_[logit(c), np.ones(len(c))], np.zeros(2)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ w))
        hessian = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2)
        w += np.linalg.solve(hessian, X.T @ (right - p))
    return w


def auroc(c, right):
    """Chance that a right answer gets more confidence than a wrong one (ties count half)."""
    gap = c[right][:, None] - c[~right][None, :]
    return np.mean(gap > 0) + 0.5 * np.mean(gap == 0)


# --- simulate -----------------------------------------------------------
spread = rng.uniform(0.3, 2.7, (QUESTIONS, 1))                    # small = hard question
z = spread * rng.normal(size=(QUESTIONS, 4))                      # the pretrained model's logits
truth = draw_options(softmax(z), 1)[:, 0]                         # so the pretrained model is calibrated
p = softmax(z / TEMPERATURE)
answer = p.argmax(1)
right = answer == truth
c = confidence(p, answer)

half = QUESTIONS // 2
if RECALIBRATE:
    a, b = fit_platt(c[:half], right[:half])
    c = 1 / (1 + np.exp(-(a * logit(c) + b)))
c, right = c[half:], right[half:]                                 # evaluate on the other half

# --- measure ------------------------------------------------------------
bins = np.minimum((c * 10).astype(int), 9)
used = [b for b in range(10) if np.any(bins == b)]
count = np.array([np.sum(bins == b) for b in used])
bin_conf = np.array([c[bins == b].mean() for b in used])
bin_acc = np.array([right[bins == b].mean() for b in used])
ece = np.sum(count / len(c) * abs(bin_acc - bin_conf))
brier = np.mean((c - right) ** 2)

order = np.argsort(-c, kind="stable")                             # most confident first
coverage = np.arange(1, len(c) + 1) / len(c)
selective = np.cumsum(right[order]) / np.arange(1, len(c) + 1)
kept = c >= TAU

# --- draw ---------------------------------------------------------------
fig, (left, mid) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
big = count >= 5                                                  # skip bins with almost no answers
x = (np.array(used)[big] + 0.5) / 10
low, high = np.minimum(bin_acc, bin_conf)[big], np.maximum(bin_acc, bin_conf)[big]
left.bar(x, bin_acc[big], 0.07, color="C0", alpha=0.75, label="accuracy in each confidence bin")
left.bar(x, high - low, 0.07, bottom=low, color="C7", alpha=0.3, label="gap to perfect calibration")
left.plot(bin_conf[big], bin_acc[big], "k.", ms=7, label="bin average; number = answers in the bin")
for xi, top, n in zip(x, high, count[big]):
    left.text(xi, top + 0.015, n, ha="center", fontsize=8.5, bbox={"fc": "white", "ec": "none", "pad": 0.6})
left.plot([0, 1], [0, 1], "k--", lw=1.2, label="perfect calibration")
left.set(xlabel="confidence", ylabel="accuracy", xlim=(0, 1), ylim=(0, 1.04))
left.set_title(f"{SOURCE} confidence, T = {TEMPERATURE}: ECE = {ece:.3f}", pad=44)
left.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)

mid.plot(coverage, np.minimum(1, right.sum() / (coverage * len(c))), "0.5", ls=":", label="perfect ranking")
mid.axhline(right.mean(), color="0.5", ls="--", lw=1.2, label="random order")
mid.plot(coverage, selective, "C1", lw=2.2, label="answer the most confident first")
if kept.any():
    mid.plot(kept.mean(), right[kept].mean(), "C1o", ms=9, label=f"abstain below τ = {TAU:.0%}")
mid.set(xlabel="coverage (share of questions answered)", ylabel="accuracy on answered", xlim=(0, 1.01), ylim=(0.3, 1.02))
mid.set_title("what abstaining buys", pad=44)
mid.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)

print(f"accuracy            {right.mean():.1%}")
print(f"mean confidence     {c.mean():.1%}")
print(f"ECE                 {ece:.3f}")
print(f"Brier score         {brier:.3f}")
print(f"AUROC               {auroc(c, right):.3f}")
print(f"answered at τ={TAU:.0%}   {kept.mean():.0%}" + (f", {right[kept].mean():.1%} of them right" if kept.any() else ""))
plt.show()
