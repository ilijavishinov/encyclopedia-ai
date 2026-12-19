"""DPO variants: IPO, KTO, ORPO, SimPO.

Trains the same small model on the same human judgements with five preference
losses, and follows the margin and the probability of the preferred answers.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SIMILARITY = 0.6       # how alike the two compared answers are (0 to 0.95)
CONSISTENCY = 0.8      # how often a judge prefers the better answer
JUDGEMENTS = 5         # judgements per pair
BETA = 0.5             # DPO, KTO: pull toward the reference model
IPO_TARGET = 2.0       # IPO: target margin 1/(2 tau)
SEED = 3

PROMPTS, ANSWERS, EMBEDDING, STEPS = 50, 8, 4, 500
TOKENS = 10            # every answer has the same length
LEARNING_RATE = 0.02
COLORS = {"DPO": "C0", "IPO": "C1", "KTO": "C2", "ORPO": "C3", "SimPO": "C5"}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def log_softmax(z):
    return z - np.logaddexp.reduce(z, axis=1, keepdims=True)


def make_world(rng):
    """Answer embeddings, reference logits, and the share of judges who prefer answer 0 (the better one)."""
    E = rng.normal(size=(PROMPTS, ANSWERS, EMBEDDING))
    E /= np.linalg.norm(E, axis=2, keepdims=True)
    good, rival = E[:, 0], E[:, 1]
    # part of the rival unlike the good answer
    other = rival - np.sum(good * rival, 1, keepdims=True) * good
    other /= np.linalg.norm(other, axis=1, keepdims=True)
    E[:, 1] = SIMILARITY * good + np.sqrt(1 - SIMILARITY**2) * other
    ref = 0.7 * rng.normal(size=(PROMPTS, ANSWERS))
    ref[:, :2] += 1                                                    # the pair is drawn from likely answers
    return E, ref, rng.binomial(JUDGEMENTS, CONSISTENCY, PROMPTS) / JUDGEMENTS


def loss_slopes(method, win, lose, ref_win, ref_lose, kl):
    """Derivatives of the loss with respect to log pi(winner) and log pi(loser)."""
    h = (win - ref_win) - (lose - ref_lose)
    if method == "DPO":                          # -log sigmoid(beta h)
        g = -BETA * sigmoid(-BETA * h)
        return g, -g
    if method == "IPO":                          # (h - target)^2
        g = 2 * (h - IPO_TARGET)
        return g, -g
    if method == "KTO":                          # each answer alone, compared with the average shift
        a, b = sigmoid(BETA * (win - ref_win) - kl), sigmoid(kl - BETA * (lose - ref_lose))
        return -BETA * a * (1 - a), BETA * b * (1 - b)
    if method == "SimPO":                        # per-token scores, margin gamma = 0.5, no reference
        scale = 2.5 / TOKENS
        g = -scale * sigmoid(-(scale * (win - lose) - 0.5))
        return g, -g
    p_win, p_lose = np.exp(win / TOKENS), np.exp(lose / TOKENS)        # ORPO, lambda = 0.5
    log_odds_ratio = win / TOKENS - np.log(1 - p_win) - lose / TOKENS + np.log(1 - p_lose)
    g = -0.5 * sigmoid(-log_odds_ratio)
    return (-1 + g / (1 - p_win)) / TOKENS, -g / (1 - p_lose) / TOKENS


def train(method, E, ref, share):
    """The trainable part is one vector per prompt, so answers with similar embeddings move together."""
    v, m, s = (np.zeros((PROMPTS, EMBEDDING)) for _ in range(3))
    r, history = log_softmax(ref), []
    for step in range(1, STEPS + 2):
        logp = log_softmax(ref + np.einsum("pae,pe->pa", E, v))
        p = np.exp(logp)
        kl = BETA * np.sum(p * (logp - r), axis=1)
        good, rival, r_good, r_rival = logp[:, 0], logp[:, 1], r[:, 0], r[:, 1]
        history.append((np.mean(good - r_good - rival + r_rival), np.mean(good - r_good)))
        # judges who preferred the good answer, and those who preferred its rival
        a1, b1 = loss_slopes(method, good, rival, r_good, r_rival, kl)
        a2, b2 = loss_slopes(method, rival, good, r_rival, r_good, kl)
        slope_good, slope_rival = share * a1 + (1 - share) * b2, share * b1 + (1 - share) * a2
        center = np.einsum("pa,pae->pe", p, E)                         # d log pi(a) / dv = E[a] - center
        g = slope_good[:, None] * (E[:, 0] - center) + slope_rival[:, None] * (E[:, 1] - center)
        m, s = 0.9 * m + 0.1 * g, 0.999 * s + 0.001 * g**2             # Adam
        v -= LEARNING_RATE * (m / (1 - 0.9**step)) / (np.sqrt(s / (1 - 0.999**step)) + 1e-8)
    return np.array(history), [p[:, 0].mean(), p[:, 1].mean(), p[:, 2:].sum(1).mean()]


# --- compute ------------------------------------------------------------
E, ref, share = make_world(np.random.default_rng(SEED))
results = {method: train(method, E, ref, share) for method in COLORS}
p0 = np.exp(log_softmax(ref))
before = [p0[:, 0].mean(), p0[:, 1].mean(), p0[:, 2:].sum(1).mean()]

# --- draw ---------------------------------------------------------------
fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(10, 7.5), layout="constrained")
h = np.linspace(-4, 10, 200)
a.plot(h, np.logaddexp(0, -BETA * h), color="C0", label="DPO: always wants a bit more")
a.plot(h, (h - IPO_TARGET) ** 2 / 4, color="C1", label="IPO (÷ 4): stops at its target")
a.set(title="loss of one pair", xlabel="margin h", ylim=(0, 4))
a.legend()
for method, color in COLORS.items():
    history = results[method][0]
    b.plot(history[:, 0], color=color, label=method)
    c.plot(history[:, 1], color=color, label=method)
if CONSISTENCY < 1:
    right = np.log(CONSISTENCY / (1 - CONSISTENCY)) / BETA
    b.axhline(right, color="k", ls="--", lw=1, label="right margin for DPO")
b.set(title="mean margin between preferred and rejected", xlabel="training step")
b.legend()
c.axhline(0, color="k", ls=":", lw=1)
c.set(title="change of log π(preferred answer)", xlabel="training step")

x = np.arange(3)
d.bar(x - 0.35, before, 0.12, color="0.7", label="before")
for i, (method, color) in enumerate(COLORS.items()):
    d.bar(x - 0.21 + 0.14 * i, results[method][1], 0.12, color=color)
d.set(title="where the probability ends up", xticks=x, ylim=(0, 1),
      xticklabels=["preferred", "rejected", f"the {ANSWERS - 2} others"])
d.legend()

print(f"pairs on which all judges agree: {np.sum((share == 0) | (share == 1))} of {PROMPTS}")
print(f"{'method':<8}{'margin':>8}{'change of log pi(preferred)':>30}")
for method, (history, _) in results.items():
    print(f"{method:<8}{history[-1, 0]:>8.2f}{history[-1, 1]:>+30.2f}")
plt.show()
