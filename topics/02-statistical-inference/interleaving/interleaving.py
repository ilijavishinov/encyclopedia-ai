"""Interleaving: let two rankers compete in one result list.

Simulates users who read and click search results, compares two rankers by team-draft
interleaving and by an ordinary A/B test, and computes how much traffic each one needs.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
ADVANTAGE = 0.2     # B's scores are less noisy than A's by this much (-0.2 to 0.4)
USER_SPREAD = 0.8   # how different users are in their eagerness to click
READ_ON = 0.75      # chance to look at the next result
RULE = "coin flip"  # who drafts first in each round: "coin flip" (fair) or "A first" (unfair)
SESSIONS = 20000
SEED = 3

DOCS, SHOWN, A_NOISE = 16, 8, 0.5
rng = np.random.default_rng(SEED)
row = np.arange(SESSIONS)


def draw_sessions():
    """Everything random about the sessions, so the same ones can be replayed with another ranker."""
    relevance = rng.random((SESSIONS, DOCS)) ** 3                      # few results are really good
    eager = 0.6 * np.exp(USER_SPREAD * rng.normal(size=(SESSIONS, 1)) - USER_SPREAD**2 / 2)
    would_click = rng.random((SESSIONS, DOCS)) < np.minimum(0.98, eager * (0.04 + 0.9 * relevance))
    depth = np.minimum(rng.geometric(1 - READ_ON, SESSIONS), SHOWN)    # how far down the user reads
    return dict(relevance=relevance, would_click=would_click, seen=np.arange(SHOWN) < depth[:, None],
                noise_a=rng.normal(size=(SESSIONS, DOCS)), noise_b=rng.normal(size=(SESSIONS, DOCS)),
                coin=rng.random((SESSIONS, SHOWN // 2)) < 0.5)


def rank(s, name, advantage):
    noise = A_NOISE * s["noise_a"] if name == "A" else (A_NOISE - advantage) * s["noise_b"]
    return np.argsort(-(s["relevance"] + noise), axis=1)


def team_draft(a, b, b_first):
    """Merge two rankings. Returns the shown documents and which of them were supplied by B."""
    shown, from_b = np.zeros((SESSIONS, SHOWN), int), np.zeros((SESSIONS, SHOWN), bool)
    used = np.zeros((SESSIONS, DOCS), bool)
    for position in range(SHOWN):
        first_pick = position % 2 == 0
        b_picks = b_first[:, position // 2] == first_pick              # the two teams alternate
        ranking = np.where(b_picks[:, None], b, a)
        best_unused = np.argmax(~used[row[:, None], ranking], axis=1)  # highest result not yet in the list
        doc = ranking[row, best_unused]
        used[row, doc] = True
        shown[:, position], from_b[:, position] = doc, b_picks
    return shown, from_b


def simulate(s, advantage):
    a, b = rank(s, "A", advantage), rank(s, "B", advantage)
    mixed, from_b = team_draft(a, b, s["coin"] if RULE == "coin flip" else np.zeros_like(s["coin"]))
    clicked = s["would_click"][row[:, None], mixed] & s["seen"]
    vote = np.sign((clicked & from_b).sum(1) - (clicked & ~from_b).sum(1))     # +1: B wins, -1: A wins
    clicks = {name: (s["would_click"][row[:, None], ranking[:, :SHOWN]] & s["seen"]).sum(1)  # A/B metric
              for name, ranking in [("A", a), ("B", b)]}
    return dict(a=a, b=b, mixed=mixed, from_b=from_b, clicked=clicked, vote=vote, clicks=clicks)


# --- compute ------------------------------------------------------------
sessions = draw_sessions()
result = simulate(sessions, ADVANTAGE)
equal = simulate(sessions, 0.0)      # same sessions with equal rankers, whose true difference is 0:
                                     # subtracting them removes most of the simulation noise
mean_vote = (result["vote"] - (equal["vote"] if RULE == "coin flip" else 0)).mean()
click_gain = (result["clicks"]["B"] - equal["clicks"]["B"]).mean()

# signal-to-noise ratio of ONE session; the z-score after n sessions is ratio * sqrt(n)
ratio_inter = mean_vote / np.sqrt((result["vote"] ** 2).mean())
ratio_ab = click_gain / np.sqrt(4 * result["clicks"]["B"].var())       # 4: traffic is split in two arms
power = lambda ratio, n: norm.cdf(ratio * np.sqrt(n) - 1.96) + norm.cdf(-ratio * np.sqrt(n) - 1.96)
needed = lambda ratio: (norm.ppf(0.975) + norm.ppf(0.8)) ** 2 / ratio**2 if ratio else np.inf

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["A", "mixed", "B"], ["votes", "power", "power"]], figsize=(9.5, 7.5),
                             height_ratios=[1.25, 1], layout="constrained")
i = np.argmax((result["clicked"].sum(1) >= 2) & (sessions["seen"].sum(1) == 5))   # an instructive session
lists = {"A": (result["a"][i, :SHOWN], np.zeros(SHOWN, bool)),
         "mixed": (result["mixed"][i], result["from_b"][i]),
         "B": (result["b"][i, :SHOWN], np.ones(SHOWN, bool))}
for key, (docs, from_b) in lists.items():
    seen = sessions["seen"][i] if key == "mixed" else np.ones(SHOWN, bool)
    colors = np.where(from_b, "C1", "C0")
    for k, doc in enumerate(docs):
        ax[key].barh(k, 1, color=colors[k], alpha=0.35 if seen[k] else 0.1, height=0.85)
        ax[key].barh(k, 0.35 * sessions["relevance"][i, doc], left=0.42, color="C2", height=0.3)
        ax[key].text(0.03, k, f"result {doc + 1}", va="center", fontsize=9)
        if key == "mixed" and result["clicked"][i, k]:
            ax[key].text(0.97, k, "click", va="center", ha="right", color="C7", weight="bold", fontsize=9)
    ax[key].set(title={"A": "ranker A alone", "B": "ranker B alone", "mixed": "what the user sees"}[key],
                ylim=(SHOWN - 0.5, -0.5), xlim=(0, 1), xticks=[], yticks=[])
ax["A"].set_xlabel("green bar: true relevance")
ax["mixed"].set_xlabel("faded: never looked at")

first = np.arange(1, 1001)
ax["votes"].plot(first, (result["vote"][:1000] > 0).cumsum(), "C1", lw=2, label="B wins")
ax["votes"].plot(first, (result["vote"][:1000] < 0).cumsum(), "C0", lw=2, label="A wins")
ax["votes"].set(title="votes in the first 1000 sessions", xlabel="session", ylabel="wins so far")
ax["votes"].legend()

n = np.logspace(2, 6, 300)
ax["power"].semilogx(n, power(ratio_inter, n), "C2", lw=2.4, label="interleaving")
ax["power"].semilogx(n, power(ratio_ab, n), "C6", lw=2.4, label="A/B test on clicks per session")
ax["power"].axhline(0.8, color="0.5", ls="--", lw=1)
ax["power"].set(title="chance to reach significance", xlabel="sessions", ylim=(0, 1.03))
ax["power"].yaxis.set_major_formatter("{x:.0%}")
ax["power"].legend(loc="lower right")

wins = [(result["vote"] == v).mean() for v in (-1, 0, 1)]
print(f"votes                      A {wins[0]:.1%}, tie {wins[1]:.1%}, B {wins[2]:.1%}")
clicks = {name: c.mean() for name, c in result["clicks"].items()}
print(f"clicks per session         A {clicks['A']:.2f}, B {clicks['B']:.2f}")
print(f"sessions for 80% power     interleaving {needed(ratio_inter):,.0f}, A/B test {needed(ratio_ab):,.0f}")
if np.isfinite(needed(ratio_ab)):
    print(f"traffic saved              {needed(ratio_ab) / needed(ratio_inter):.1f}x")
print(f"power with 300 sessions    interleaving {power(ratio_inter, 300):.0%}, "
      f"A/B test {power(ratio_ab, 300):.0%}")
plt.show()
