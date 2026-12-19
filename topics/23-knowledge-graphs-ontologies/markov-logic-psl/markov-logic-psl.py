"""Markov logic and probabilistic soft logic (PSL).

Friends and smokers with weighted rules: exact probabilities from all 65,536 worlds,
a Gibbs estimate, and the soft truth values of PSL from a convex problem.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
W_FRIENDS = 1.1                      # Friends(x,y) and Smokes(x) => Smokes(y)
W_CANCER = 1.5                       # Smokes(x) => Cancer(x)
W_NO_SMOKE = 1.0                     # most people do not smoke
W_NO_CANCER = 1.0                    # most people do not have cancer
EVIDENCE = {"Anna": 1, "Gus": 0}     # known: 1 smokes, 0 does not
PERSON = "Bob"                       # person in the curve
GIBBS_ROUNDS = 20000
SEED = 0

PEOPLE = ["Anna", "Bob", "Cem", "Dana", "Eli", "Fay", "Gus", "Hana"]
FRIENDS = np.array([(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)])
N = len(PEOPLE)
left, right = FRIENDS.T
known = np.array([name in EVIDENCE for name in PEOPLE])
value = np.array([EVIDENCE.get(name, 0) for name in PEOPLE])

# every world is one row: 8 columns "smokes", then 8 columns "has cancer"
worlds = (np.arange(2 ** (2 * N))[:, None] >> np.arange(2 * N)) & 1
worlds = worlds[(worlds[:, :N][:, known] == value[known]).all(1)]
smokes, cancer = worlds[:, :N], worlds[:, N:]


# --- Markov logic ------------------------------------------------------------
def exact(w_friends):
    """Weigh each world by exp(sum of the weights of the rules it satisfies), then add up."""
    same = smokes[:, left] == smokes[:, right]
    n_friends = (1 + same).sum(1)                        # each friendship gives two groundings, x->y and y->x
    n_cancer = (cancer >= smokes).sum(1)                 # broken only by "smokes and no cancer"
    score = (w_friends * n_friends + W_CANCER * n_cancer
             + W_NO_SMOKE * (1 - smokes).sum(1) + W_NO_CANCER * (1 - cancer).sum(1))
    p = np.exp(score - score.max())
    p /= p.sum()
    return p @ smokes, p @ cancer, int(same.all(1).sum())


def gibbs(rounds, rng):
    """Re-decide one statement at a time, given all others; returns the running average of Smokes(x)."""
    sigmoid = lambda z: 1 / (1 + np.exp(-z))
    friends = [np.r_[right[left == i], left[right == i]] for i in range(N)]
    s = np.where(known, value, rng.integers(0, 2, N))
    c = rng.integers(0, 2, N)
    total, trace = np.zeros(N), []
    for r in range(1, rounds + 1):
        u = rng.random((2, N))
        for i in range(N):
            if not known[i]:
                pull = W_FRIENDS * (2 * s[friends[i]] - 1).sum() - W_NO_SMOKE - W_CANCER * (1 - c[i])
                s[i] = u[0, i] < sigmoid(pull)
            c[i] = u[1, i] < sigmoid(W_CANCER * s[i] - W_NO_CANCER)
        total += s
        trace.append(total / r)
    return np.array(trace)


# --- PSL -----------------------------------------------------------------------
def soft_logic(w_friends, steps=3000):
    """Truth values in [0, 1] with the smallest weighted sum of squared distances to satisfaction."""
    s, c = np.where(known, value, 0.5).astype(float), np.full(N, 0.5)
    rate = 1 / (2 * (W_NO_SMOKE + W_CANCER + W_NO_CANCER + 16 * w_friends) + 1)
    for _ in range(steps):
        gap_cancer = np.maximum(0, s - c)                # distance of Smokes(x) => Cancer(x)
        gap_friends = s[left] - s[right]                 # one of the two directions is always the broken one
        grad_s = 2 * W_NO_SMOKE * s + 2 * W_CANCER * gap_cancer
        np.add.at(grad_s, left, 2 * w_friends * gap_friends)
        np.add.at(grad_s, right, -2 * w_friends * gap_friends)
        grad_c = 2 * W_NO_CANCER * c - 2 * W_CANCER * gap_cancer
        s = np.where(known, value, np.clip(s - rate * grad_s, 0, 1))
        c = np.clip(c - rate * grad_c, 0, 1)
    return s, c


# --- compute ------------------------------------------------------------
p_smokes, p_cancer, clean = exact(W_FRIENDS)
soft_smokes, soft_cancer = soft_logic(W_FRIENDS)
trace = gibbs(GIBBS_ROUNDS, np.random.default_rng(SEED))
error = np.abs(trace - p_smokes).max(1)
weights = np.linspace(0, 4, 17)
who = PEOPLE.index(PERSON)
curve = np.array([(exact(w)[0][who], soft_logic(w)[0][who]) for w in weights])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(10, 6.6), layout="constrained")
x = np.arange(N)
panels = [(ax[0, 0], "Smokes(x)", p_smokes, soft_smokes), (ax[0, 1], "Cancer(x)", p_cancer, soft_cancer)]
for axis, name, p, soft in panels:
    axis.bar(x - 0.2, p, 0.38, color="C1", label="Markov logic: probability")
    axis.bar(x + 0.2, soft, 0.38, color="C0", label="PSL: soft truth")
    axis.set(title=name, ylim=(0, 1.05))
    axis.set_xticks(x, [f"{q}*" if k else q for q, k in zip(PEOPLE, known)], fontsize=8)
ax[0, 0].hlines(trace[-1], x - 0.42, x + 0.02, color="k", lw=2, label="Gibbs estimate")
ax[0, 0].legend(fontsize=8)
ax[0, 0].set_xlabel("* = known")
ax[1, 0].plot(weights, curve[:, 0], color="C1", label="Markov logic")
ax[1, 0].plot(weights, curve[:, 1], color="C0", label="PSL")
ax[1, 0].axvline(W_FRIENDS, color="0.5", ls=":")
ax[1, 0].set(title=f"how much the friends count: {PERSON}", xlabel="weight of the friendship rule",
             ylim=(0, 1))
ax[1, 0].legend(fontsize=8)
ax[1, 1].loglog(np.arange(1, GIBBS_ROUNDS + 1), error, color="0.2")
ax[1, 1].set(title="Gibbs sampling", xlabel="rounds", ylabel="largest error")

print(f"worlds that fit the evidence      {len(worlds)}")
print(f"  of these, no friendship broken  {clean}")
print("person   P(smokes)  soft   P(cancer)  soft")
for i, name in enumerate(PEOPLE):
    print(f"{name:<8}{p_smokes[i]:8.3f}{soft_smokes[i]:8.2f}{p_cancer[i]:10.3f}{soft_cancer[i]:8.2f}")
print(f"largest Gibbs error               {error[min(99, GIBBS_ROUNDS - 1)]:.3f} "
      f"after {min(100, GIBBS_ROUNDS)} rounds, "
      f"{error[-1]:.3f} after {GIBBS_ROUNDS}")
plt.show()
