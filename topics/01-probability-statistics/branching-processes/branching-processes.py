"""Probability generating functions & branching processes.

Finds the extinction probability as a fixed point of the generating function (the cobweb) and checks
it by growing 400 family trees for 25 generations.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
OFFSPRING = "poisson"   # poisson, geometric (superspreaders), binomial (0, 1 or 2 children), lotka
LAM = 1.5               # mean number of children, R0 (0.5 to 3; lotka ignores it)
GENERATIONS = 25
LINEAGES = 400
SEED = 1
CAP = 1_000_000         # a lineage this large is safe: stop counting

P0, B, C = 0.4825, 0.2126, 0.5893   # Lotka (1931), sons per man: p_0 = P0, p_k = B * C^(k-1)
p_geom, p_bin = 1 / (1 + LAM), min(1, LAM / 2)


def pgf(s):
    """G(s) = E[s^X] = sum of p_k s^k for the number of children X."""
    return {"poisson": lambda: np.exp(LAM * (s - 1)),
            "geometric": lambda: p_geom / (1 - (1 - p_geom) * s),
            "binomial": lambda: (1 - p_bin + p_bin * s) ** 2,
            "lotka": lambda: P0 + B * s / (1 - C * s)}[OFFSPRING]()


def children(parents, rng):
    """Total offspring of each group of `parents` individuals (the sum of that many independent X)."""
    if OFFSPRING == "poisson":
        return rng.poisson(LAM * parents)
    if OFFSPRING == "geometric":                    # a sum of geometrics is negative binomial
        return rng.negative_binomial(parents, p_geom)
    if OFFSPRING == "binomial":
        return rng.binomial(2 * parents, p_bin)
    fathers = rng.binomial(parents, 1 - P0)         # lotka: who has sons at all, then how many extra
    return fathers + np.where(fathers > 0, rng.negative_binomial(np.maximum(fathers, 1), 1 - C), 0)


def extinct_by(generations):
    """P(extinct by generation n) = G applied n times to 0."""
    q = [0.0]
    for _ in range(generations):
        q.append(pgf(q[-1]))
    return np.array(q)


# --- compute ------------------------------------------------------------
# the slope of G at s = 1 is the mean number of children
mean = {"poisson": LAM, "geometric": LAM, "binomial": 2 * p_bin, "lotka": B / (1 - C) ** 2}[OFFSPRING]
q_n = extinct_by(GENERATIONS)
q = 1.0 if mean <= 1 + 1e-9 else extinct_by(5000)[-1]   # the smallest solution of G(s) = s

rng = np.random.default_rng(SEED)
size = np.ones((GENERATIONS + 1, LINEAGES), dtype=np.int64)
for g in range(GENERATIONS):
    alive = size[g] > 0
    size[g + 1] = 0
    size[g + 1, alive] = np.minimum(children(size[g, alive], rng), CAP)
    size[g + 1, size[g] >= CAP] = CAP
extinct = size[-1] == 0

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
s = np.linspace(0, 1, 200)
left.plot(s, s, "--", color="0.4", lw=1.4, label="diagonal G(s) = s")
left.plot([0, 1], [1 - mean, 1], ":", color="C3", label=f"slope at 1 = mean m = {mean:.2f}")
left.plot(s, pgf(s), color="C0", lw=2.4, label="PGF G(s) = E[s^X]")
left.step(np.r_[0, q_n[:-1]], q_n, where="post", color="C1", lw=1.4)
left.plot(q_n[:-1], q_n[1:], ".-", ls="none", color="C1", ms=7, label="cobweb: P(extinct by generation n)")
left.plot(q, q, "o", color="C7", ms=9, label=f"extinction probability q = {q:.3f}")
left.set(title=f"generating function, {OFFSPRING}", xlabel="s", ylabel="G(s)", xlim=(0, 1.02), ylim=(0, 1.02),
         aspect="equal")
left.legend(loc="lower right" if pgf(0) > 0.4 else "upper left")

for dead, color, width, name in [(True, "0.6", 1.2, "extinct"), (False, "C0", 1.5, "surviving")]:
    shown = size[:, :40][:, extinct[:40] == dead]
    right.plot(np.log10(1 + shown), color=color, lw=width)
    right.plot([], color=color, lw=width, label=f"{name} lineage")
right.plot(np.log10(1 + mean ** np.arange(GENERATIONS + 1.0)), "k--", label="mean E[Zₙ] = mⁿ")
right.set(title="40 of the simulated lineages", xlabel="generation n", ylabel="individuals Zₙ (log scale)",
          xlim=(0, GENERATIONS), ylim=(0, 6.2), yticks=range(7),
          yticklabels=["0", "10", "100", "1k", "10k", "100k", "1M"])
right.legend(loc="upper left")

print(f"mean children m = G'(1)      {mean:.3f}")
print(f"P(no children) = G(0)        {pgf(0.0):.3f}")
print(f"extinction probability q     {q:.3f}")
print(f"extinct by generation {GENERATIONS}     {q_n[-1]:.3f}   (G applied {GENERATIONS} times to 0)")
print(f"simulated                    {extinct.mean():.3f}   ({extinct.sum()} of {LINEAGES} lineages)")
plt.show()
