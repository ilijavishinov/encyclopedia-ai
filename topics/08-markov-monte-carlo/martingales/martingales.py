"""Martingales & optional stopping: no betting system beats a fair game.

Simulates thousands of gamblers betting on a coin at even money with a staking plan and a stopping rule, and
compares the average final wealth with the start (optional stopping) and with an exact calculation for flat bets.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
P_WIN = 0.5        # win probability per round, 0.4 .. 0.6
STAKE = "flat"     # "flat" (1 unit), "double" (double after a loss), "fraction" (20% of wealth), "kelly" (2p - 1)
BANKROLL = 20      # starting wealth in units, 10 .. 100
STOP = "ahead"     # "fixed" (200 rounds), "ahead" (as soon as ahead), "target" (+50% or broke)
GAMBLERS = 4000
HORIZON = 1000     # nobody plays longer (the fixed rule plays 200)
BROKE = 0.01       # below this a gambler counts as broke
SEED = 1


def simulate(rng):
    """All gamblers at once, round by round; returns final wealth, total stake and the wealth paths."""
    T = 200 if STOP == "fixed" else HORIZON
    frac = 0.2 if STAKE == "fraction" else max(0.0, 2 * P_WIN - 1)
    w = np.full(GAMBLERS, float(BANKROLL))
    bet = np.ones(GAMBLERS)                       # the doubler's next stake
    staked = np.zeros(GAMBLERS)
    history = [w.copy()]
    for _ in range(T):
        playing = w >= BROKE
        if STOP == "ahead":
            playing &= w <= BANKROLL + 1e-9
        if STOP == "target":
            playing &= w < 1.5 * BANKROLL - 1e-9
        stake = {"flat": np.ones(GAMBLERS), "double": bet}.get(STAKE, frac * w)
        stake = np.where(playing, np.minimum(stake, w), 0.0)  # never more than you have
        if not stake.any():
            break
        win = rng.random(GAMBLERS) < P_WIN
        w = w + np.where(win, stake, -stake)
        staked += stake
        bet = np.where(stake > 0, np.where(win, 1.0, 2 * bet), bet)
        history.append(w.copy())
    return w, staked, np.array(history)


def exact_flat():
    """Exact distribution of the final wealth for flat 1-unit bets (dynamic programming over integer wealth)."""
    T = 200 if STOP == "fixed" else HORIZON
    top = {"ahead": BANKROLL + 1, "target": int(np.ceil(1.5 * BANKROLL))}.get(STOP, BANKROLL + T)
    d = np.zeros(top + 1)
    d[BANKROLL] = 1
    absorbing = np.zeros(top + 1, bool)
    absorbing[0] = True
    absorbing[top] = STOP != "fixed"
    for _ in range(T):
        moving = np.where(absorbing, 0, d)
        d = np.where(absorbing, d, 0) + P_WIN * np.r_[0, moving[:-1]] + (1 - P_WIN) * np.r_[moving[1:], 0]
    return d @ np.arange(top + 1), d[0], d[BANKROLL + 1:].sum()


rng = np.random.default_rng(SEED)
final, staked, history = simulate(rng)
mean, se = final.mean(), final.std() / np.sqrt(GAMBLERS)

# --- draw ---------------------------------------------------------------
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
for k in range(40):                               # a path stops changing once its gambler stops
    path = history[:, k]
    stopped = np.flatnonzero(np.diff(path) != 0)
    end = stopped[-1] + 2 if len(stopped) else 1
    ax.plot(path[:end], lw=1, alpha=0.8)
ax.axhline(BANKROLL, color="k", ls="--", lw=1, label="starting bankroll")
top = max(1.6 * BANKROLL, np.quantile(final, 0.99) * 1.05)
ax.set(xlabel="round", ylabel="wealth (units)", ylim=(0, top), title=f"40 of {GAMBLERS} gamblers: {STAKE}, stop {STOP}")
ax.legend(loc="upper right")

bx.hist(np.minimum(final, top), bins=50, range=(0, top), color="0.6")
bx.axvline(mean, color="C3", lw=2.5, label=f"average {mean:.2f}")
bx.axvline(np.median(final), color="C6", lw=2.5, ls=":", label=f"median {np.median(final):.2f}")
bx.axvline(BANKROLL, color="k", ls="--", lw=1, label=f"start {BANKROLL}")
bx.set(xlabel="final wealth (last bar: everything above)", ylabel="gamblers", title=f"p = {P_WIN}")
bx.legend()

print(f"average final wealth     {mean:.2f} +- {2 * se:.2f}")
print(f"start + (2p-1) x stake   {BANKROLL + (2 * P_WIN - 1) * staked.mean():.2f}")
print(f"median final wealth      {np.median(final):.2f}")
print(f"ended ahead / broke      {np.mean(final > BANKROLL + 1e-9):.1%} / {np.mean(final < BROKE):.1%}")
if STAKE == "flat":
    e_mean, e_broke, e_ahead = exact_flat()
    print(f"exact (flat bets)        average {e_mean:.2f}, broke {e_broke:.1%}, ahead {e_ahead:.1%}")
plt.show()
