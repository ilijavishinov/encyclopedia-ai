"""Online learning & regret: following expert advice.

Plays three strategies against four kinds of worlds and tracks the regret:
how much more they lose than the best single expert in hindsight.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
WORLD = "change"   # one: one expert is better, change: the best expert changes,
                   # foe: nature punishes the leader, coin: all experts flip coins
ETA = 0.1          # learning rate of Hedge
EXPERTS = 6
ROUNDS = 600
SHARE = 0.01       # part of the trust that fixed share redistributes in every round
SHOW = "Hedge"     # trust to draw: Hedge, fixed share, follow the leader
SEED = 1


def make_losses(world, n, rounds, rng):
    """A table of 0/1 losses, one row per round, one column per expert."""
    if world == "foe":                            # whoever has the best record loses the next round
        losses, total = np.zeros((rounds, n)), np.zeros(n)
        for t in range(rounds):
            losses[t, np.argmin(total)] = 1
            total += losses[t]
        return losses
    chance = np.full((rounds, n), 0.5)
    order = rng.permutation(n)
    if world == "one":
        chance[:, order[0]] = 0.4
    if world == "change":                         # four periods, each with its own good expert
        period = 4 * np.arange(rounds) // rounds
        chance[np.arange(rounds), order[period % n]] = 0.2
    return (rng.random((rounds, n)) < chance).astype(float)


def play(strategy, losses, eta):
    """Returns the trust in each expert before every round."""
    rounds, n = losses.shape
    trust, total, history = np.full(n, 1 / n), np.zeros(n), np.zeros((rounds, n))
    for t, loss in enumerate(losses):
        if strategy == "follow the leader":
            trust = np.eye(n)[np.argmin(total)]
        history[t] = trust
        total += loss
        if strategy != "follow the leader":
            trust = trust * np.exp(-eta * loss)   # bad advice costs a fixed percentage of the trust
            trust /= trust.sum()
        if strategy == "fixed share":
            trust = (1 - SHARE) * trust + SHARE / n
    return history


def regret(trust, losses):
    mine = np.cumsum((trust * losses).sum(1))
    return mine - np.cumsum(losses, axis=0).min(1)


# --- compute ------------------------------------------------------------
losses = make_losses(WORLD, EXPERTS, ROUNDS, np.random.default_rng(SEED))
STRATEGIES = {"follow the leader": "C1", "Hedge": "C0", "fixed share": "C2"}
trust = {s: play(s, losses, ETA) for s in STRATEGIES}
curves = {s: regret(trust[s], losses) for s in STRATEGIES}
etas = np.logspace(-3, 1, 17)
final = {s: [regret(play(s, losses, e), losses)[-1] for e in etas] for s in ("Hedge", "fixed share")}
best_eta = np.sqrt(8 * np.log(EXPERTS) / ROUNDS)
guarantee = np.sqrt(ROUNDS * np.log(EXPERTS) / 2)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(9, 8.5), height_ratios=[1, 1.3, 1.2], layout="constrained")
ax[0].stackplot(np.arange(ROUNDS), trust[SHOW].T, alpha=0.8)
ax[0].set(title=f"how {SHOW} divides its trust among {EXPERTS} experts", xlabel="round", ylabel="trust",
          xlim=(0, ROUNDS), ylim=(0, 1))
for s, color in STRATEGIES.items():
    ax[1].plot(curves[s], color=color, lw=2, label=s)
ax[1].axhline(guarantee, color="C6", ls="--", label="guarantee √(½ T ln N) for Hedge with the best η")
ax[1].set(xlabel="round", ylabel="regret", xlim=(0, ROUNDS))
ax[1].legend()
for s in final:
    ax[2].semilogx(etas, final[s], color=STRATEGIES[s], lw=2, label=s)
fine = np.logspace(-3, 1, 200)
ax[2].semilogx(fine, np.log(EXPERTS) / fine + fine * ROUNDS / 8, "C6--", label="bound ln N / η + η T / 8")
ax[2].axvline(ETA, color="k", ls=":", lw=1.2)
ax[2].set(xlabel="learning rate η", ylabel="final regret",
          ylim=(1.1 * min(0, *final["Hedge"], *final["fixed share"]), 1.15 * max(*final["Hedge"], 1.6 * guarantee)))
ax[2].legend()

print(f"loss of the best expert    {losses.sum(0).min():.0f} in {ROUNDS} rounds")
for s in STRATEGIES:
    print(f"regret: {s:<19}{curves[s][-1]:.1f}")
print(f"best η in theory           {best_eta:.3f}, guarantee {guarantee:.1f}")
plt.show()
