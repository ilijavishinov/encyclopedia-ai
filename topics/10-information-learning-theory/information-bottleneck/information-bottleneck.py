"""Information bottleneck: keep only what matters.

Compresses 60 inputs into a few summary states that stay informative about a
target Y, and shows how new states split off as relevance becomes more valuable.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BETA = 10               # value of a relevant bit in the left plot (1 to 158)
INPUTS = "families"     # families, groups, continuum
STATES = 6              # summary states available
N = 60                  # number of inputs
SEED = 4

rng = np.random.default_rng(SEED)
betas = 10 ** np.linspace(0, 2.2, 70)


def make_inputs():
    """Each row is p(y | x) for one input: a point in the triangle of three-class probabilities."""
    if INPUTS == "continuum":
        a = (np.arange(N) + 0.5) / N
        p, noise = np.c_[0.04 + (1 - a) ** 1.5, 0.04 + 0.75 * np.sin(np.pi * a), 0.04 + a**1.5], 0.08
    elif INPUTS == "groups":
        p, noise = (0.07 + 0.79 * np.eye(3))[np.arange(N) % 3], 0.25
    else:
        p, noise = np.array([[0.8, 0.1, 0.1], [0.12, 0.62, 0.26], [0.12, 0.3, 0.58]])[np.arange(N) % 3], 0.17
    p = p * np.exp(rng.normal(0, noise, p.shape))
    return p / p.sum(1, keepdims=True)


def bottleneck(p_y_x, beta, p_t, p_y_t, rounds=400):
    """Alternate: assign inputs softly to states with similar predictions, then average the members."""
    for _ in range(rounds):
        kl = (p_y_x * np.log(p_y_x)).sum(1, keepdims=True) - p_y_x @ np.log(p_y_t).T
        score = np.log(p_t) - beta * kl
        assign = np.exp(score - score.max(1, keepdims=True))
        assign /= assign.sum(1, keepdims=True)                        # p(t | x)
        p_t = assign.mean(0) + 1e-12
        updated = assign.T @ p_y_x / N + 1e-14
        updated /= updated.sum(1, keepdims=True)                      # p(y | t)
        change = (abs(updated - p_y_t).max(1) * np.minimum(1, STATES * p_t)).max()
        p_y_t = updated
        if change < 1e-5:
            break
    return assign, p_t / p_t.sum(), p_y_t


def information(joint):
    """Mutual information in bits of a joint probability table."""
    independent = joint.sum(1, keepdims=True) * joint.sum(0)
    used = joint > 1e-14
    return (joint[used] * np.log2(joint[used] / independent[used])).sum()


def distinct(p_t, p_y_t):
    """Merge states that make the same prediction. Returns a list of (weight, prediction)."""
    groups = []
    for w, y in sorted(zip(p_t, p_y_t), key=lambda g: -g[0]):
        if w < 0.004:
            continue
        twin = next((g for g in groups if np.linalg.norm(g[1] - y) < 0.025), None)
        if twin:
            twin[1], twin[0] = (twin[1] * twin[0] + y * w) / (twin[0] + w), twin[0] + w
        else:
            groups.append([w, y])
    return groups


# --- compute: raise beta slowly, always starting from the previous solution ---
p_y_x = make_inputs()
p_y = p_y_x.mean(0)
p_t, p_y_t = np.full(STATES, 1 / STATES), np.tile(p_y, (STATES, 1))
path = []
for beta in betas:
    p_y_t = p_y_t * np.exp(rng.normal(0, 0.02, p_y_t.shape))  # a nudge, so that states can split if it pays
    p_y_t /= p_y_t.sum(1, keepdims=True)
    p_t = (p_t + 0.02 / STATES) / 1.02
    assign, p_t, p_y_t = bottleneck(p_y_x, beta, p_t, p_y_t)
    path.append((assign, information(assign / N), information(p_t[:, None] * p_y_t), distinct(p_t, p_y_t),
                 p_t, p_y_t))
size, use = np.array([[s[1], s[2]] for s in path]).T
total = information(p_y_x / N)
k = abs(np.log(betas / BETA)).argmin()
assign, _, _, groups, _, centres = path[k]
# the know-nothing solution becomes unstable at 1 / (second eigenvalue of this matrix)
predicted = 1 / np.linalg.eigvalsh(p_y_x.T @ p_y_x / N / np.sqrt(np.outer(p_y, p_y)))[-2]
splits = [(b, len(s[3])) for b, s in zip(betas, path)]
first_split = next(b for b, n in splits if n > 1)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["map", "curve"], ["tree", "tree"]], figsize=(9, 8), height_ratios=[1.2, 1],
                             layout="constrained")
corners = np.array([[0, 0], [1, 0], [0.5, np.sqrt(0.75)]])            # corner = certain of one class
ax["map"].plot(*corners[[0, 1, 2, 0]].T, "0.5", lw=1)
for i, (w, y) in enumerate(groups):
    ax["map"].scatter(*(y @ corners), s=1500 * w, color=f"C{i}", alpha=0.3)
    ax["map"].scatter(*(y @ corners), s=70, marker="x", color=f"C{i}")
predictions = np.array([g[1] for g in groups])
nearest = [np.linalg.norm(predictions - centres[t], axis=1).argmin() for t in assign.argmax(1)]
ax["map"].scatter(*(p_y_x @ corners).T, s=18, c=[f"C{i}" for i in nearest], edgecolor="white", lw=0.5)
for c, (x, y) in enumerate(corners):
    ax["map"].text(x, y + (0.04 if c == 2 else -0.08), f"surely Y = {c + 1}", ha="center")
ax["map"].set(title=f"β = {betas[k]:.1f}: {len(groups)} states (×) summarise {N} inputs", aspect="equal",
              ylim=(-0.12, 0.98))
ax["map"].axis("off")
ax["curve"].plot(size, use, "C0", lw=2.5, label="best summaries found")
ax["curve"].plot(size[k], use[k], "C1o", ms=9)
ax["curve"].axhline(total, color="k", ls="--", label="all there is: I(X;Y)")
ax["curve"].plot([0, total], [0, total], "0.5", ls=":", label="usefulness = size")
ax["curve"].set(xlabel="size I(X;T), bits", ylabel="usefulness I(T;Y), bits")
ax["curve"].legend(loc="lower right")
for b, s in zip(betas, path):
    ax["tree"].scatter([b] * len(s[3]), [g[1][1] for g in s[3]], s=[40 * g[0] + 4 for g in s[3]], color="C2")
ax["tree"].axvline(betas[k], color="C1", ls="--")
ax["tree"].axvline(predicted, color="0.6", ls=":", label="first split predicted by theory")
ax["tree"].set(xscale="log", xlabel="β", ylabel="prediction P(Y = 2 | t)", title="states split as β grows",
               ylim=(0, 1))
ax["tree"].legend()

print(f"beta {betas[k]:.1f}                   {len(groups)} distinct states")
print(f"size I(X;T)                {size[k]:.3f} bits")
print(f"usefulness I(T;Y)          {use[k]:.3f} bits")
print(f"relevant information kept   {use[k] / total:.1%} of {total:.3f} bits")
print(f"naming the input itself     {np.log2(N):.2f} bits")
print(f"first split                found at {first_split:.2f}, predicted {predicted:.2f}")
changes = [f"{n} from {b:.1f}" for (b, n), (_, before) in zip(splits[1:], splits) if n != before]
print("number of states           " + ", ".join(changes))
plt.show()
