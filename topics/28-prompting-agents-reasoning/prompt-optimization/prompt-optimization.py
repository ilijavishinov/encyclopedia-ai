"""Automatic prompt optimisation on a toy prompt space: random search, OPRO-style edits, GEPA-style reflection.

A prompt is a set of 14 instruction lines (on/off) plus up to 3 of 6 worked examples. A simulated LLM at
temperature 0 answers word problems of 6 types; every prompt line shifts the logit of success for each type.
The search sees only right/wrong answers on a dev set and a budget of LLM calls. We compare the winner's
dev score with its exact held-out accuracy.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---
DEV = 60              # dev-set size, 5 .. 200
BUDGET = 2000         # LLM calls, 200 .. 10000
STRATEGY = "gepa"     # "random", "opro" or "gepa"
SEED = 1
REPEATS = 30          # searches per strategy for the comparison

TYPES = ["units", "negation", "percent", "multi-step", "rounding", "format"]
BASE = np.array([0.3, 0.0, -0.3, -0.6, 0.5, 0.2])
HINTS = ["Convert all quantities to the same unit before computing.", "Watch for 'not' and 'except': they flip what is counted.",
         "A percentage of a percentage multiplies; do not add them.", "Break the problem into steps and solve them in order.",
         "Round only at the end, to the precision asked.", "Answer with the number only, no words.", "Think step by step.",
         "Be concise.", "Answer as fast as you can.", "Trust your intuition rather than calculating.",
         "Restate the question before answering.", "You are a world-class mathematician.", "If unsure, give your best guess.",
         "Ignore the units; only the numbers matter."]
NH, ND, MAXD, SD = len(HINTS), 6, 3, 1.2
EFF = np.zeros((NH, 6))
EFF[np.arange(6), np.arange(6)] = 1.5                     # lines 0-5 each fix one question type
EFF[6] = 0.4; EFF[6, 5] = -0.4                            # "think step by step" helps, but hurts the answer format
EFF[7, 3], EFF[7, 5] = -1.0, 0.3                          # "be concise" skips steps
EFF[8] = -0.6; EFF[9] = -0.8; EFF[9, 4] = -0.2; EFF[10] = 0.05; EFF[12] = -0.3; EFF[13, 0] = -1.5
DEFF = 0.1 + 1.0 * np.eye(6)                              # a worked example helps its own type most


def logits(c):
    h, d = c
    z = BASE + EFF[list(h)].sum(0) + DEFF[list(d)].sum(0)
    return z - 0.07 * max(0, len(h) + len(d) - 3)          # long prompts cost a little everywhere


xs, ws = np.polynomial.hermite_e.hermegauss(40)
ws = ws / ws.sum()
sig = lambda z: 1 / (1 + np.exp(-z))
true_acc = lambda c: np.mean([ws @ sig(z + SD * xs) for z in logits(c)])   # exact held-out accuracy


def make_dev(rng, n):
    return rng.integers(6, size=n), SD * rng.normal(size=n), rng.random(n)


def answers(c, dev, idx=None):
    t, u, v = dev if idx is None else (dev[0][idx], dev[1][idx], dev[2][idx])
    return (v < sig(logits(c)[t] + u)).astype(int)        # temperature 0: each question is fixed right or wrong


def random_edit(c, rng):
    h, d = set(c[0]), list(c[1])
    k = rng.integers(NH + ND)
    if k < NH:
        h ^= {k}
    else:
        k -= NH
        if k in d: d.remove(k)
        elif len(d) < MAXD: d.append(k)
        else: d[rng.integers(MAXD)] = k
    return frozenset(h), tuple(d)


def search(strategy, dev, budget, rng):
    n = len(dev[0]); pool, front, log, used = [], [], [], 0

    def full(c):
        nonlocal used, front
        sc = answers(c, dev); used += n; e = dict(c=c, sc=sc, dev=sc.mean(), acc=true_acc(c), at=used); pool.append(e)
        dom = lambda a, b: np.all(a["sc"] >= b["sc"]) and np.any(a["sc"] > b["sc"])
        if not any(dom(o, e) or np.array_equal(o["sc"], e["sc"]) for o in front):
            front = [o for o in front if not dom(e, o)] + [e]
        best = max(pool, key=lambda q: q["dev"]); log.append((used, best["dev"], best["acc"]))
        return e

    full((frozenset(), ()))
    while used + (4 if strategy == "gepa" else n) <= budget:
        if strategy == "random":
            full((frozenset(np.flatnonzero(rng.random(NH) < 0.5)), tuple(rng.choice(ND, rng.integers(MAXD + 1), replace=False))))
        elif strategy == "opro":                            # edit one of the three best-scored prompts
            top = sorted(pool, key=lambda q: -q["dev"])[:3]
            c = random_edit(top[min(len(top) - 1, int(rng.random() * rng.random() * 3))]["c"], rng)
            full(random_edit(c, rng) if rng.random() < 0.5 else c)
        else:                                               # GEPA: Pareto parent, reflect on a recorded failure, minibatch check
            w = np.array([1 + e["sc"].sum() for e in front]); par = front[rng.choice(len(front), p=w / w.sum())]
            fails = np.flatnonzero(par["sc"] == 0); h, d = set(par["c"][0]), list(par["c"][1])
            if len(fails) and rng.random() < 0.8:
                t = dev[0][rng.choice(fails)]
                bad = [k for k in h if EFF[k, t] < 0]
                if bad:                                                  # remove a line that hurts this type
                    h.discard(bad[rng.integers(len(bad))])
                elif t not in h:                                         # add the missing fixer line
                    h.add(t)
                elif t not in d:                                         # add a worked example of this type
                    if len(d) < MAXD: d.append(t)
                    else: d[rng.integers(MAXD)] = t
                c = (frozenset(h), tuple(d)) if (bad or (frozenset(h), tuple(d)) != par["c"]) else random_edit(par["c"], rng)
            else:
                c = random_edit(par["c"], rng)
            mb = rng.integers(n, size=4); used += 4
            if answers(c, dev, mb).sum() >= par["sc"][mb].sum() and used + n <= budget:
                full(c)
    return pool, log


rng = np.random.default_rng(SEED)
dev = make_dev(rng, DEV)
pool, log = search(STRATEGY, dev, BUDGET, rng)
win = max(pool, key=lambda q: q["dev"])
print(f"{STRATEGY}: {len(pool)} candidates, winner dev {win['dev']:.3f}, held-out {win['acc']:.3f}, "
      f"seed prompt {true_acc((frozenset(), ())):.3f}")
print("winning prompt:", [HINTS[k] for k in sorted(win["c"][0])], [TYPES[k] for k in win["c"][1]])

avg = {}
for s in ["random", "opro", "gepa"]:
    r = []
    for k in range(REPEATS):                              # a fresh dev set and search for each repeat
        rr = np.random.default_rng(5000 + k)
        r.append(search(s, make_dev(rr, DEV), BUDGET, rr)[0])
    best = [max(p, key=lambda q: q["dev"]) for p in r]
    avg[s] = (np.mean([b["dev"] for b in best]), np.mean([b["acc"] for b in best]))
    print(f"{s:6s} average over {REPEATS}: dev {avg[s][0]:.3f}, held-out {avg[s][1]:.3f}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
at, bd, ba = np.array(log).T
a1.scatter([e["at"] for e in pool], [e["dev"] for e in pool], s=10, c="grey", alpha=0.5, label="each candidate (dev)")
a1.step(at, bd, where="post", label="best so far: dev score")
a1.step(at, ba, where="post", label="same prompt: held-out accuracy")
a1.set(xlabel="LLM calls used", ylabel="accuracy", ylim=(0, 1), title=f"one {STRATEGY} search, dev set of {DEV}")
a1.legend()
x = np.arange(3)
a2.bar(x - 0.2, [avg[s][0] for s in avg], 0.4, label="winner's dev score")
a2.bar(x + 0.2, [avg[s][1] for s in avg], 0.4, label="winner's held-out accuracy")
a2.set(xticks=x, xticklabels=list(avg), ylim=(0, 1), title=f"average of {REPEATS} searches, {BUDGET} calls")
a2.legend()
plt.show()
