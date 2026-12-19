"""LoRA: fine-tuning with a tiny low-rank update.

Learns a change of a weight matrix as the product of two thin matrices, and compares
the remaining error with the best that any matrix of that rank can do.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
RANK = 2               # r: rank of the LoRA update, 1 to 16
TRUE_RANK = 6          # rank of the change we want to learn
DECAY = 0.55           # each singular value is this fraction of the one before
LEARNING_RATE = 0.05
STEPS = 400
D = 32                 # the weight matrix is D x D
LORA_ALPHA = RANK      # the update is alpha / r * B A; alpha = r keeps the factor at 1
SEED = 0

rng = np.random.default_rng(SEED)


def random_directions(n):
    """n perpendicular unit vectors, as the columns of a D x n matrix."""
    return np.linalg.qr(rng.normal(size=(D, n)))[0]


# --- the frozen weight and the change that fine-tuning should make ------
W0 = rng.normal(0, 0.35, (D, D))
singular_values = 3 * DECAY ** np.arange(TRUE_RANK)
target = random_directions(TRUE_RANK) * singular_values @ random_directions(TRUE_RANK).T

# --- train only B and A by gradient descent -----------------------------
scale = LORA_ALPHA / RANK
B = np.zeros((D, RANK))                              # zero: training starts at the pretrained model
A = rng.normal(0, 1 / np.sqrt(D), (RANK, D))         # random: otherwise B would get no gradient
errors = []
for step in range(STEPS + 1):
    difference = scale * B @ A - target
    errors.append((difference**2).sum())
    grad_B = scale * difference @ A.T                # chain rule for 1/2 |difference|^2
    grad_A = scale * B.T @ difference
    B, A = B - LEARNING_RATE * grad_B, A - LEARNING_RATE * grad_A
update = scale * B @ A

# the best possible rank-r matrix keeps the r largest singular values (Eckart-Young)
U, s, Vt = np.linalg.svd(target)
best = U[:, :RANK] * s[:RANK] @ Vt[:RANK]
floor = (s[RANK:] ** 2).sum()

# merged for inference: same result, no extra work
x = rng.normal(size=D)
separate = W0 @ x + scale * (B @ (A @ x))
merged = (W0 + update) @ x

# --- draw ---------------------------------------------------------------
fig = plt.figure(figsize=(10, 6), layout="constrained")
top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.15])
top_limit = abs(target).max()
panels = [("pretrained W₀ (frozen)", W0, 1.2), ("wanted change ΔW*", target, top_limit),
          (f"learned BA (rank {RANK})", update, top_limit), ("still missing: ΔW* − BA", target - update,
                                                             top_limit)]
for ax, (title, M, limit) in zip(top.subplots(1, 4), panels):
    ax.imshow(M, cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set(title=title, xticks=[], yticks=[])

left, right = bottom.subplots(1, 2)
i = np.arange(1, 17)
left.bar(i, s[:16], 0.8, color=["C0" if k <= RANK else "0.8" for k in i])
left.axvline(RANK + 0.5, color="C1", ls="--", label=f"rank r = {RANK}")
left.set(title="singular values of ΔW* (blue: kept)", xlabel="i", ylabel="σᵢ", ylim=(0, 3.3),
         xticks=range(1, 17, 3))
left.legend()
right.plot(errors, label="‖ΔW* − BA‖²")
right.axhline(floor, color="C1", ls="--", label="best possible at this rank: Σσᵢ² beyond r")
right.set(title="training error", xlabel="step", ylabel="squared error", xlim=(0, STEPS), ylim=(0, None))
right.legend(loc="upper right")

full, lora = D * D, RANK * 2 * D
print(f"trainable parameters  {lora} = r(d + k), full fine-tuning {full} ({full / lora:.1f}x more)")
print(f"error after {STEPS} steps {errors[-1]:.3f}")
print(f"Eckart-Young floor    {floor:.3f}")
print(f"distance to the truncated SVD   {np.linalg.norm(update - best):.3f}")
print(f"merged vs separate output       {abs(merged - separate).max():.0e} difference")
plt.show()
