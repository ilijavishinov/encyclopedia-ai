"""Rejection sampling fine-tuning & STaR.

A toy model tries every problem, keeps the attempts with the right final
answer, fine-tunes on them and repeats. Tracks right answers and sound
reasoning separately.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ATTEMPTS = 4               # attempts k per problem
LUCK = 0.35                # success rate of the shortcut
CARRY_OVER = 0.3           # how much kinds of problems learn from each other (0 to 0.9)
FILTER = 0.0               # share of unsound solutions caught by an extra check
RATIONALIZE = False        # show the answer as a hint for unsolved problems
SHOW_ROUND = 1             # round shown in the upper plot
SEED = 11

KINDS = ["easy", "medium", "hard", "very hard"]
WAYS = ["sound reasoning", "shortcut (a guess)", "muddle"]
PROBLEMS, ROUNDS, RUNS = 40, 10, 12
START = np.array([[0.35, 0.35, 0.3], [0.15, 0.45, 0.4], [0.04, 0.46, 0.5], [0.005, 0.445, 0.55]])
SOUND = np.array([0.95, 0.88, 0.8, 0.7])                     # success rate of sound reasoning
SUCCESS = np.column_stack([SOUND, np.full(4, LUCK), np.full(4, 0.03)])


def collect(policy, rng):
    """Sample attempts and keep the right ones. Returns kept data without and with hints (kinds x ways)."""
    kept, hinted = np.zeros((4, 3)), np.zeros((4, 3))
    for kind in range(4):
        way = rng.choice(3, size=(PROBLEMS, ATTEMPTS), p=policy[kind])
        keep = rng.random(way.shape) < SUCCESS[kind][way]
        keep &= ~((way > 0) & (rng.random(way.shape) < FILTER))
        counts = np.stack([(keep & (way == w)).sum(1) for w in range(3)], axis=1)
        solved = counts.sum(1) > 0
        # a solved problem counts once
        kept[kind] = (counts[solved] / counts[solved].sum(1, keepdims=True)).sum(0)
        if RATIONALIZE:                          # working backward from the answer favours the sound route
            q = policy[kind] * [8, 1, 0.2]
            way = rng.choice(3, size=(~solved).sum(), p=q / q.sum())
            way = way[(way == 0) | (rng.random(len(way)) >= FILTER)]
            hinted[kind] = np.bincount(way, minlength=3)
    return kept, hinted


def finetune(data):
    """Always from the starting model: logits = start + part shared by all kinds + part of each kind."""
    shared, own = np.zeros(3), np.zeros((4, 3))
    ridge_shared, ridge_own = 0.5 / max(CARRY_OVER, 1e-3), 0.5 / (1 - CARRY_OVER)
    n = data.sum(1, keepdims=True)
    for _ in range(250):
        p = START * np.exp(shared + own)
        p /= p.sum(1, keepdims=True)
        gradient = data - n * p                  # gradient of the log-likelihood of the kept solutions
        own += 0.02 * (gradient - ridge_own * own)
        if CARRY_OVER > 0:
            shared += 0.008 * (gradient.sum(0) - ridge_shared * shared)
    p = START * np.exp(shared + own)
    return p / p.sum(1, keepdims=True)


def star(rng):
    policy, history = START, []
    for _ in range(ROUNDS + 1):
        kept, hinted = collect(policy, rng)
        history.append((policy, kept, hinted))
        policy = finetune(kept + hinted)
    return history


# --- compute ------------------------------------------------------------
runs = [star(np.random.default_rng(SEED + r)) for r in range(RUNS)]
policies = np.array([[step[0] for step in run] for run in runs])          # runs x rounds x kinds x ways
right = (policies * SUCCESS).sum(3).mean(axis=(0, 2))
sound_by_kind = (policies[..., 0] * SOUND).mean(0)
sound = sound_by_kind.mean(1)

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.5, 8), layout="constrained")
policy, kept, hinted = runs[0][SHOW_ROUND - 1]
colors, y = ["C0", "C3", "0.7"], np.arange(4)
left, left_data = np.zeros(4), np.zeros(4)
for w, name in enumerate(WAYS):
    top.barh(y - 0.14, policy[:, w], 0.46, left=left, color=colors[w], label=name)
    top.barh(y + 0.24, kept[:, w] / PROBLEMS, 0.2, left=left_data, color=colors[w])
    left, left_data = left + policy[:, w], left_data + kept[:, w] / PROBLEMS
for w in range(3):
    top.barh(y + 0.24, hinted[:, w] / PROBLEMS, 0.2, left=left_data, color=colors[w], alpha=0.45)
    left_data = left_data + hinted[:, w] / PROBLEMS
top.set(title=f"round {SHOW_ROUND}: ways of solving (wide bars), training set they produce (narrow bars)",
        yticks=y, yticklabels=KINDS, xlabel="share of attempts / of problems", xlim=(0, 1))
top.invert_yaxis()
top.grid(False)
top.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=3)

bottom.fill_between(range(ROUNDS + 1), sound, right, color="C3", alpha=0.2,
                    label="right for the wrong reason")
bottom.plot(right, "k", lw=2, label="right answer")
bottom.plot(sound, color="C0", lw=2, label="right answer by sound reasoning")
bottom.plot(sound_by_kind[:, 3], color="C0", ls="--", label="the same, very hard problems only")
bottom.set(title=f"mean of {RUNS} runs", xlabel="rounds done", ylabel="share of attempts", ylim=(0, 1))
bottom.legend(loc="upper left", ncols=2)

print(f"{'rounds':>6}{'right':>9}{'sound':>9}{'very hard, sound':>19}")
for r in (0, 1, 3, 10):
    print(f"{r:>6}{right[r]:>9.0%}{sound[r]:>9.0%}{sound_by_kind[r, 3]:>19.0%}")
plt.show()
