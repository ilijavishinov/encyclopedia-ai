"""Indian buffet process.

First draws a feature table from the prior (customers choosing dishes), then
uses the same prior to discover the hidden parts of noisy images, without being
told how many there are (accelerated collapsed Gibbs sampling).
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit, gammaln

# --- knobs (same as on the page) ---------------------------------------
ALPHA_BUFFET = 3.0     # dishes per customer in the buffet
CUSTOMERS = 50
IMAGES = 100           # number of images in the learning problem
NOISE = 0.5            # noise in the images
ALPHA = 1.0            # alpha of the prior in the learning problem
START_BLURRY = True    # assume extra noise in the first 60 sweeps (annealing)
SWEEPS = 200
SEED = 11

PART_SD = 0.5          # typical size of a pixel in a part
SHAPES = ["010000 111000 010000 000000 000000 000000", "000111 000101 000111 000000 000000 000000",
          "000000 000000 000000 100000 110000 111000", "000000 000000 000000 000111 000010 000010"]


def buffet(n, alpha):
    """Rows = customers, columns = dishes in the order in which they were first tried."""
    table = np.zeros((n, 0), int)
    for i in range(1, n + 1):
        known = rng.random(table.shape[1]) < table.sum(0) / i          # popular dishes are taken more often
        fresh = rng.poisson(alpha / i)                                 # dishes nobody has had before
        table = np.hstack([table, np.zeros((n, fresh), int)])
        table[i - 1] = np.r_[known, np.ones(fresh, bool)]
    return table


def sweep(Z, noise):
    """Visit every image once and resample which parts it contains."""
    n, d = X.shape
    Z = Z.copy()
    for i in range(n):
        used = Z.sum(0) - Z[i]
        Z, used = Z[:, used > 0], used[used > 0]                       # parts that nobody else uses disappear
        others = np.delete(np.arange(n), i)
        # posterior of the parts given all other images: mean A, covariance noise² * M
        M = np.linalg.inv(Z[others].T @ Z[others] + (noise / PART_SD) ** 2 * np.eye(Z.shape[1]))
        A = M @ (Z[others].T @ X[others])
        z = Z[i].copy()

        def loglik(z, fresh=0):                                        # how well is image i predicted?
            var = noise ** 2 * (1 + z @ M @ z) + fresh * PART_SD ** 2
            return -0.5 * d * np.log(var) - 0.5 * ((X[i] - z @ A) ** 2).sum() / var

        for k in range(len(z)):
            with_k, without_k = z.copy(), z.copy()
            with_k[k], without_k[k] = 1, 0
            log_odds = np.log(used[k] / (n - used[k])) + loglik(with_k) - loglik(without_k)
            z = with_k if rng.random() < expit(log_odds) else without_k
        counts = np.arange(5)                                          # brand new parts, only for this image
        logp = counts * np.log(ALPHA / n) - gammaln(counts + 1) + [loglik(z, c) for c in counts]
        fresh = rng.choice(counts, p=np.exp(logp - np.logaddexp.reduce(logp)))
        Z = np.hstack([Z, np.zeros((n, fresh))])
        Z[i] = np.r_[z, np.ones(fresh)]
    return Z


# --- compute -----------------------------------------------------------
rng = np.random.default_rng(SEED)
table = buffet(CUSTOMERS, ALPHA_BUFFET)
evenings = [buffet(CUSTOMERS, ALPHA_BUFFET) for _ in range(40)]
harmonic = np.cumsum(1 / np.arange(1, CUSTOMERS + 1))
print(f"buffet: {table.shape[1]} dishes, {table.sum(1).mean():.1f} per customer; expected "
      f"{ALPHA_BUFFET * harmonic[-1]:.1f}, mean of 40 evenings {np.mean([t.shape[1] for t in evenings]):.1f}")

parts = np.array([[int(c) for c in s.replace(" ", "")] for s in SHAPES], float)
truth = (rng.random((IMAGES, 4)) < 0.35).astype(float)
truth[truth.sum(1) == 0, rng.integers(4)] = 1
X = truth @ parts + NOISE * rng.normal(size=(IMAGES, 36))
Z = rng.integers(0, 2, (IMAGES, 1)).astype(float)
number = []
for t in range(SWEEPS):
    extra = 0.6 * max(0, 1 - t / 60) if START_BLURRY else 0
    Z = sweep(Z, np.hypot(NOISE, extra))
    number.append(Z.shape[1])
Z = Z[:, np.argsort(-Z.sum(0))]
found = np.linalg.solve(Z.T @ Z + (NOISE / PART_SD) ** 2 * np.eye(Z.shape[1]), Z.T @ X)
match = (parts @ found.T / np.linalg.norm(parts, axis=1)[:, None] / np.linalg.norm(found, axis=1)).max(1)
values, times = np.unique(number[50:], return_counts=True)
print("number of parts after sweep 50:", {int(v): f"{c / times.sum():.0%}" for v, c in zip(values, times)})
print(f"true parts recovered: {(match > 0.9).sum()} of 4, error of the rebuilt images "
      f"{np.sqrt(((Z @ found - truth @ parts) ** 2).mean()):.3f} (noise {NOISE})")

# --- draw --------------------------------------------------------------
fig = plt.figure(figsize=(10, 9), layout="constrained")
grid = fig.add_gridspec(6, 8)
ax = fig.add_subplot(grid[:2, :4])
ax.imshow(table, aspect="auto", cmap="Blues", interpolation="nearest")
ax.set(title="who took which dish", xlabel="dish", ylabel="customer")
ax.grid(False)
ax = fig.add_subplot(grid[:2, 4:])
for t in evenings:
    ax.plot(range(1, CUSTOMERS + 1), (np.cumsum(t, 0) > 0).sum(1), color="0.75", lw=0.8)
ax.plot(range(1, CUSTOMERS + 1), (np.cumsum(table, 0) > 0).sum(1), "C0", lw=2.5, label="this evening")
ax.plot(range(1, CUSTOMERS + 1), ALPHA_BUFFET * harmonic, "k--", label="expected: α · H_N")
ax.set(title="number of different dishes", xlabel="customers served")
ax.legend()
rows = [("images", X), ("rebuilt", Z @ found), ("parts found", found[:8])]
for r, (name, pictures) in enumerate(rows):
    for j, picture in enumerate(pictures[:8]):
        ax = fig.add_subplot(grid[2 + r, j])
        ax.imshow(picture.reshape(6, 6), cmap="PuOr", vmin=-1.2, vmax=1.2)
        share = f" {Z[:, j].mean():.0%}" if r == 2 else ""
        ax.set(xticks=[], yticks=[], title=(name if j == 0 else "") + share)
ax = fig.add_subplot(grid[5, :])
ax.plot(range(1, SWEEPS + 1), number, label="parts in use")
ax.axhline(4, color="k", ls="--", label="true number")
ax.set(xlabel="sweep", ylim=(0, max(number) + 1))
ax.legend(loc="lower right")
plt.show()
