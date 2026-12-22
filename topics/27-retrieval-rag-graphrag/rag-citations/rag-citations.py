"""Citations & attribution in RAG: citation recall and precision of three ways to cite.

Simulated answers of 6 statements over 5 retrieved passages. The true support of each statement is known,
so ALCE-style recall and precision can be computed with a perfect judge, while the citing methods only see
noisy scores.
"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METHOD = "generator"   # "generator" (cites while writing), "similar" (most similar passage), "nli" (NLI check)
TAU = 0.5              # NLI threshold (0.05 ... 0.95)
NOISE = 1.2            # checker noise (0.3 ... 3)
INVENTED = 0.2         # share of invented statements (0 ... 0.5)
SEED = 21

N_ANS, N_STMT, N_PASS, MU = 300, 6, 5, 3.0
PAIRS = list(combinations(range(N_PASS), 2))
rng = np.random.default_rng(SEED)


def make_statement():
    a, b, look = rng.permutation(N_PASS)[:3]
    u = rng.random()
    return dict(kind="one" if u < 0.65 else "either" if u < 0.8 else "both", a=a, b=b, look=look,
                uh=rng.random(), zp=rng.normal(size=N_PASS), zpair=rng.normal(size=len(PAIRS)),
                zs=rng.normal(size=N_PASS), g1=rng.random(), g2=rng.random())


answers = [[make_statement() for _ in range(N_STMT)] for _ in range(N_ANS)]
sig = lambda z: 1 / (1 + np.exp(-z))


def kind(s, invented):
    return "none" if s["uh"] < invented else s["kind"]


def supports(s, cited, invented):
    k, c = kind(s, invented), set(cited)
    return {"one": s["a"] in c, "either": s["a"] in c or s["b"] in c,
            "both": s["a"] in c and s["b"] in c, "none": False}[k]


def cite(s, method, tau, noise, invented):
    k = kind(s, invented)
    if method == "generator":                    # fixed habits of the generator
        if k == "none":
            return [s["look"]] if s["g1"] < 0.8 else []
        right = [s["a"], s["b"]] if k == "both" and s["g2"] < 0.5 else [s["a"]]
        return right if s["g1"] < 0.7 else [s["look"]] if s["g1"] < 0.9 else right + [s["look"]]
    if method == "similar":                      # topic similarity, not support
        on_topic = [s["a"]] + ([s["b"]] if k != "one" else [])
        sim = [(0.8 if k == "none" else 1) if p in on_topic else 0.8 if p == s["look"] else 0 for p in range(N_PASS)]
        return [int(np.argmax(np.array(sim) + 0.4 * s["zs"]))]
    half = [s["a"], s["b"]] if k == "both" else []
    z = [MU * (1 if supports(s, [p], invented) else -0.5 if p == s["look"] or p in half else -1) for p in range(N_PASS)]
    p_single = sig(np.array(z) + noise * s["zp"])
    if p_single.max() >= tau:
        return [int(p_single.argmax())]
    p_pair = sig(np.array([MU * (1 if supports(s, q, invented) else -1) for q in PAIRS]) + noise * s["zpair"])
    return list(PAIRS[p_pair.argmax()]) if p_pair.max() >= tau else []   # else: flag as unsupported


def scores(method, tau=TAU, noise=NOISE, invented=INVENTED):
    rec = n_cit = good = inv = flagged = sup = lost = 0
    for ans in answers:
        for s in ans:
            C = cite(s, method, tau, noise, invented)
            ok = supports(s, C, invented)
            rec += ok
            n_cit += len(C)
            # ALCE: a citation is precise if the statement is supported and the citation alone supports it
            # or is needed (without it the rest does not support)
            good += sum(ok and (supports(s, [c], invented) or not supports(s, [x for x in C if x != c], invented))
                        for c in C)
            if kind(s, invented) == "none":
                inv += 1
                flagged += not C
            else:
                sup += 1
                lost += not C
    n = N_ANS * N_STMT
    return dict(recall=rec / n, precision=good / max(n_cit, 1), flagged=flagged / max(inv, 1),
                uncited=lost / max(sup, 1), ceiling=sup / n)


taus = np.round(np.arange(0.05, 0.951, 0.05), 2)
curve = [scores("nli", t) for t in taus]
compare = {m: scores(m) for m in ["generator", "similar", "nli"]}

fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
for k, c in [("recall", "C0"), ("precision", "C2"), ("flagged", "C1"), ("uncited", "C3")]:
    ax[0].plot(taus, [s[k] for s in curve], color=c, lw=2, label=k)
ax[0].axhline(curve[0]["ceiling"], color="0.5", ls="--", label="recall ceiling")
ax[0].axvline(TAU, color="k", lw=0.8, ls=":")
ax[0].set(xlabel="NLI threshold τ", ylabel="share", ylim=(0, 1.02), title=f"post-hoc NLI check, noise {NOISE}")
ax[0].legend(fontsize=8)
x = np.arange(3)
for j, (k, c) in enumerate([("recall", "C0"), ("precision", "C2"), ("flagged", "C1")]):
    ax[1].bar(x + (j - 1) * 0.27, [compare[m][k] for m in compare], 0.25, color=c, label=k)
ax[1].set(xticks=x, xticklabels=["generator", "most similar", f"NLI, τ = {TAU}"], ylabel="share", ylim=(0, 1.02),
          title="three ways to cite")
ax[1].legend(fontsize=8)

s = scores(METHOD)
print(f"method {METHOD}: citation recall {s['recall']:.0%}, precision {s['precision']:.0%}, "
      f"invented flagged {s['flagged']:.0%}, supported but uncited {s['uncited']:.0%}, ceiling {s['ceiling']:.0%}")
plt.show()
