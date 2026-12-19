"""DAPO, GSPO & RL stability tricks.

Trains a toy policy on checkable rewards with three kinds of clipping: per
token and symmetric (GRPO), per token with more room upward (DAPO), and one
decision for each whole answer (GSPO).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EPS_HIGH = 0.28            # DAPO: upper clip limit
DYNAMIC_SAMPLING = False   # DAPO: redraw groups in which all answers are right or all are wrong
LEARNING_RATE = 10.0
JITTER = 0.0               # random jumps of token log-probabilities, as from changing expert routing
SHOW_ROUND = 15            # round shown in the lower plots
SEED = 20

PROBLEMS, GROUP, LENGTH, VOCAB, FORKS = 4, 12, 16, 4, 4
ROUNDS, INNER, RUNS = 60, 4, 8
P_CORRECT = np.array([0.02, 0.15, 0.4, 0.7, 0.95])   # chance of a right answer given 0-4 good choices
CLIP = {"GRPO": (0.2, 0.2), "DAPO": (0.2, EPS_HIGH), "GSPO": (0.015, 0.02)}


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def sample_group(pi, forks, rng):
    """GROUP answers to one problem. pi: (LENGTH, VOCAB)."""
    positions, good = forks
    u = rng.random((GROUP, LENGTH, 1))
    tokens = np.minimum((pi.cumsum(1) < u).sum(2), VOCAB - 1)
    n_good = (tokens[:, positions] == good).sum(1)
    return tokens, rng.random(GROUP) < P_CORRECT[n_good]


def expected_success(pi, forks):
    chances = np.array([1.0])                        # distribution of the number of good choices
    for t, g in zip(*forks):
        chances = np.convolve(chances, [1 - pi[t, g], pi[t, g]])
    return chances @ P_CORRECT


def train(method, rng):
    low, high = CLIP[method]
    theta = np.zeros((PROBLEMS, LENGTH, VOCAB))
    theta[..., 0] = 1.5
    forks = [(rng.permutation(LENGTH)[:FORKS], rng.integers(1, VOCAB, FORKS)) for _ in range(PROBLEMS)]
    for p, (positions, _) in enumerate(forks):       # at a fork every alternative starts at 6%
        theta[p, positions, 0] = np.log((1 - 0.06 * (VOCAB - 1)) / 0.06)
    success, entropy, clipped, snapshots = [], [], [], []
    for _ in range(ROUNDS):
        old = softmax(theta)
        success.append(np.mean([expected_success(old[p], forks[p]) for p in range(PROBLEMS)]))
        entropy.append(-np.sum(old * np.log(old + 1e-12), axis=-1).mean())
        groups = []
        for p in range(PROBLEMS):
            for _ in range(8 if method == "DAPO" and DYNAMIC_SAMPLING else 1):
                tokens, right = sample_group(old[p], forks[p], rng)
                if 0 < right.sum() < GROUP:
                    break
            advantage = (right - right.mean()) / right.std() if right.std() > 0 else np.zeros(GROUP)
            groups.append((p, tokens, right, advantage))
        for inner in range(INNER):                   # several updates on the same answers
            new, t = softmax(theta), np.arange(LENGTH)
            for p, tokens, right, advantage in groups:
                log_ratio = np.log(new[p, t, tokens] / old[p, t,
                                                           tokens]) + JITTER * rng.normal(size=tokens.shape)
                if method == "GSPO":                 # one ratio per answer: the geometric mean
                    log_ratio = np.repeat(log_ratio.mean(1, keepdims=True), LENGTH, 1)
                ratio, A = np.exp(log_ratio), advantage[:, None]
                stop = np.where(A > 0, ratio > 1 + high, ratio < 1 - low)
                push = np.where(stop, 0, ratio * A)
                grad = np.einsum("gt,gtv->tv", push, np.eye(VOCAB)[tokens] - new[p])
                theta[p] += LEARNING_RATE / (LENGTH * GROUP) * grad
                if inner == INNER - 1 and right.std() > 0:
                    clipped.append(stop.mean())
                if inner == INNER - 1 and p == 0:
                    snapshots.append((np.where(stop, np.nan, push), right))
    return success, entropy, np.mean(clipped), snapshots[SHOW_ROUND - 1]


# --- compute ------------------------------------------------------------
results = {}
for method in CLIP:
    runs = [train(method, np.random.default_rng(SEED + r)) for r in range(RUNS)]
    results[method] = (np.mean([r[0] for r in runs], 0), np.mean([r[1] for r in runs], 0),
                       np.mean([r[2] for r in runs]), runs[0][3])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["success"] * 3, ["entropy"] * 3, list(CLIP)], figsize=(9, 9),
                             height_ratios=[1.2, 1, 1.3], layout="constrained")
colors = {"GRPO": "C3", "DAPO": "C0", "GSPO": "C2"}
names = {"GRPO": "GRPO: token clip ±0.2", "DAPO": f"DAPO: upper limit {EPS_HIGH}",
         "GSPO": "GSPO: one clip per answer"}
for method, (success, entropy, _, _) in results.items():
    ax["success"].plot(success, color=colors[method], label=names[method])
    ax["entropy"].plot(entropy, color=colors[method])
ax["success"].set(title=f"correct answers (mean of {RUNS} runs)", ylim=(0, 1))
ax["success"].legend()
ax["entropy"].set(title="entropy: how much variety is left", xlabel="round", ylim=(0, None))
for method in CLIP:
    push, right = results[method][3]
    order = np.argsort(~right, kind="stable")
    image = np.ma.masked_invalid(push[order])
    ax[method].imshow(image, cmap="RdBu", vmin=-2, vmax=2, aspect="auto")
    ax[method].set_facecolor("0.85")
    ax[method].set(title=f"{method}, round {SHOW_ROUND}", xlabel="token", yticks=range(GROUP),
                   yticklabels=["right" if r else "wrong" for r in right[order]])
    ax[method].grid(False)
fig.supxlabel("lower plots: blue = token pushed up, red = pushed down, grey = clipped", fontsize=10)

print(f"{'':<8}{'round 40':>10}{'round 60':>10}{'entropy at the end':>20}{'tokens clipped':>16}")
for method, (success, entropy, clipped, _) in results.items():
    print(f"{method:<8}{success[39]:>10.0%}{success[-1]:>10.0%}{entropy[-1]:>20.2f}{clipped:>16.0%}")
plt.show()
