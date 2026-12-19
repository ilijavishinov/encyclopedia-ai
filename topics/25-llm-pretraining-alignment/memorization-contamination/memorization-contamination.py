"""Memorization and contamination: plant secrets, leak a benchmark, try to filter it out.

A small neural network learns a hidden rule from practice texts (4 words and an
answer). Random secrets and leaked benchmark questions are mixed in.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SIZES = [4, 8, 16, 32]   # hidden units of the trained models
LEAKED = 0.5             # share of the benchmark that is part of the training data
REPLACED = 0             # words of each leaked question replaced by a synonym: 0, 1 or 4
COPIES = 8               # copies of each leaked question
FILTER = 0               # remove texts sharing this many words with a test question (0: no filter, 2, 3, 4)
STEPS = 2000             # training steps
SEED = 1

SLOTS, PAIRS, ANSWERS = 4, 14, 5                             # word w and word w + 14 mean the same
COPY_LEVELS = [1, 2, 4, 8, 16, 32]
rng = np.random.default_rng(SEED)
slot = np.arange(SLOTS)
effect = np.random.default_rng(5).standard_normal((SLOTS, PAIRS, ANSWERS))


def rule(x):
    """The hidden rule: every word votes for the answers, the meaning counts and not the word."""
    return effect[slot, x % PAIRS].sum(1).argmax(1)


def questions(n):
    return rng.integers(0, 2 * PAIRS, (n, SLOTS))


# --- the training texts -------------------------------------------------
practice = questions(2500)
answer = np.where(rng.random(2500) < .15, rng.integers(0, ANSWERS, 2500), rule(practice))   # 15% faulty
secrets = questions(40 * len(COPY_LEVELS))                   # answers that contradict the rule
secret_answer = (rule(secrets) + rng.integers(1, ANSWERS, len(secrets))) % ANSWERS
secret_copies = np.repeat(COPY_LEVELS, 40)
bench = questions(400)
leak = bench[:round(400 * LEAKED)].copy()
for row in leak:
    swap = rng.permutation(SLOTS)[:REPLACED]
    row[swap] = (row[swap] + PAIRS) % (2 * PAIRS)


def passes(x):
    """False for texts that share FILTER or more words with a benchmark question."""
    shared = (x[:, None] == bench[None]).sum(2).max(1)
    return shared < FILTER if FILTER else np.ones(len(x), bool)


good, missed = passes(practice), passes(leak)
X = np.concatenate([practice[good], np.repeat(secrets, secret_copies, 0), np.repeat(leak[missed], COPIES, 0)])
Y = np.concatenate([answer[good], np.repeat(secret_answer, secret_copies),
                    np.repeat(rule(bench[:len(leak)])[missed], COPIES)])
exam = questions(4000)                                       # new questions, never seen


def train(hidden):
    """One hidden layer; a word is its meaning plus a small difference. Returns a function x -> answer."""
    p = [rng.normal(0, .3, (SLOTS, PAIRS, hidden)), rng.normal(0, .03, (SLOTS, 2 * PAIRS, hidden)),
         np.zeros(hidden), rng.normal(0, .1, (hidden, ANSWERS)), np.zeros(ANSWERS)]
    mean, square = [0 * q for q in p], [0 * q for q in p]

    def forward(x):
        h = np.tanh(p[0][slot, x % PAIRS].sum(1) + p[1][slot, x].sum(1) + p[2])
        z = np.exp(h @ p[3] + p[4])
        return h, z / z.sum(1, keepdims=True)

    for k in range(1, STEPS + 1):
        i = rng.integers(0, len(X), 64)
        h, d = forward(X[i])
        d[np.arange(64), Y[i]] -= 1                          # slope of the loss at the output
        d /= 64
        back = d @ p[3].T * (1 - h * h)
        word = np.zeros_like(p[1])
        np.add.at(word, (slot, X[i]), back[:, None])
        grads = [word[:, :PAIRS] + word[:, PAIRS:], word, back.sum(0), h.T @ d, d.sum(0)]
        for q, g, m, s, speed in zip(p, grads, mean, square, (1, .1, 1, 1, 1)):      # Adam
            m += .1 * (g - m)
            s += .001 * (g * g - s)
            rate = .01 * speed * max(.1, 1 - k / STEPS)
            q -= rate * m / (1 - .9**k) / (np.sqrt(s / (1 - .999**k)) + 1e-8)
    return lambda x: forward(x)[1].argmax(1)


# --- train every size, test, draw -----------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
if FILTER:
    print(f"the filter caught {1 - missed.mean():.0%} of the leaks and removed {1 - good.mean():.0%} of the good texts")
print("size   public score   new questions   secrets recited with 1, 2, 4, ... 32 copies")
public, fair = [], []
for hidden in SIZES:
    model = train(hidden)
    public.append((model(bench) == rule(bench)).mean())
    fair.append((model(exam) == rule(exam)).mean())
    recited = (model(secrets) == secret_answer).reshape(len(COPY_LEVELS), -1).mean(1)
    ax1.semilogx(COPY_LEVELS, recited, "o-", base=2, label=f"{hidden} units")
    print(f"{hidden:>4} {public[-1]:>13.0%} {fair[-1]:>15.0%}        " + "  ".join(f"{v:>4.0%}" for v in recited))
ax1.set_xticks(COPY_LEVELS, COPY_LEVELS)
ax1.set(xlabel="copies in the training data", ylabel="secrets recited", ylim=(0, 1.03),
        title="more copies, larger model: more memory")
ax1.legend()
pos = np.arange(len(SIZES))
ax2.plot(pos, public, "o-", lw=2.5, color="C0", label="public benchmark")
ax2.plot(pos, fair, "o--", lw=2.5, color="C2", label="new questions")
ax2.fill_between(pos, fair, public, color="C0", alpha=.1)
ax2.set_xticks(pos, SIZES)
ax2.set(xlabel="hidden units", ylabel="right answers", ylim=(0, 1.03),
        title=f"{LEAKED:.0%} of the benchmark leaked: is it skill?")
ax2.legend(loc="lower right")
plt.show()
