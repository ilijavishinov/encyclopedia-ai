"""Tensor decompositions: CP, Tucker and tensor trains.

Twelve bottles hold unknown mixtures of three dyes. CP recovers the spectrum
of every dye from the stack of measurements; a flattened SVD cannot.
"""
from itertools import permutations

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
RANK = 3         # number of parts R in the CP model
NOISE = 0.05     # measurement noise relative to the signal
OVERLAP = 0.4    # how much the spectra of the dyes overlap (0 to 0.95)
BOTTLE = 0       # bottle shown in the top row
SWEEPS = 250     # alternating least squares sweeps
SEED = 4

I, J, K = 12, 24, 20   # bottles, emission wavelengths, excitation wavelengths
rng = np.random.default_rng(SEED)


def bump(n, centre, width):
    x = (np.arange(n) + 0.5) / n
    y = np.exp(-((x - centre) ** 2) / (2 * width**2))
    return y / np.linalg.norm(y)


def make_data():
    o = 1 - OVERLAP
    emission = np.c_[bump(J, 0.5 - 0.3 * o, 0.07), bump(J, 0.52, 0.09), bump(J, 0.5 + 0.28 * o, 0.08)]
    excitation = np.c_[bump(K, 0.5 - 0.22 * o, 0.08), bump(K, 0.5 + 0.3 * o, 0.1), bump(K, 0.47, 0.07)]
    amounts = rng.uniform(0.1, 1.3, (I, 3))
    clean = np.einsum("ir,jr,kr->ijk", amounts, emission, excitation)
    return clean + NOISE * np.sqrt((clean**2).mean()) * rng.normal(size=clean.shape), emission, excitation


def cp_als(X, rank, sweeps, starts=3):
    """Fix two factor matrices, solve least squares for the third, and rotate the roles."""
    best = None
    for _ in range(starts):
        factors = [rng.uniform(size=(n, rank)) for n in X.shape]
        for _ in range(sweeps):
            for mode, sums in enumerate(["ijk,jr,kr->ir", "ijk,ir,kr->jr", "ijk,ir,jr->kr"]):
                a, b = [f for m, f in enumerate(factors) if m != mode]
                gram = (a.T @ a) * (b.T @ b) + 1e-10 * np.eye(rank)
                factors[mode] = np.linalg.solve(gram, np.einsum(sums, X, a, b).T).T
            for f in factors[1:]:                              # keep unit-length spectra, put the size in the amounts
                size = np.linalg.norm(f, axis=0)
                f /= size
                factors[0] = factors[0] * size
        error = relative_error(X, np.einsum("ir,jr,kr->ijk", *factors))
        if best is None or error < best[0]:
            best = (error, factors)
    return best


def unfold(X, mode):
    return np.moveaxis(X, mode, 0).reshape(X.shape[mode], -1)


def leading(X, mode, rank):
    """Top left singular vectors of the tensor flattened along one direction."""
    return np.linalg.svd(unfold(X, mode), full_matrices=False)[0][:, :rank]


def tucker(X, rank):
    """Higher-order SVD: project every direction on its own leading singular vectors."""
    U, V, W = (leading(X, mode, rank) for mode in range(3))
    core = np.einsum("ijk,ip,jq,ks->pqs", X, U, V, W, optimize=True)
    return np.einsum("pqs,ip,jq,ks->ijk", core, U, V, W, optimize=True)


def tensor_train(X, rank):
    """Split off one direction at a time with a truncated SVD."""
    U, s, Vt = np.linalg.svd(X.reshape(I, -1), full_matrices=False)
    first, rest = U[:, :rank], s[:rank, None] * Vt[:rank]
    U, s, Vt = np.linalg.svd(rest.reshape(-1, K), full_matrices=False)
    middle, last = U[:, :rank].reshape(min(rank, I), J, -1), s[:rank, None] * Vt[:rank]
    return np.einsum("ip,pjq,qk->ijk", first, middle, last)


def relative_error(X, model):
    return np.linalg.norm(X - model) / np.linalg.norm(X)


def align(found, truth):
    """Match columns to the true dyes (order and sign are arbitrary); returns matched columns and mean |cosine|."""
    unit = found / np.linalg.norm(found, axis=0)
    unit = np.c_[unit, np.zeros((len(unit), max(0, 3 - unit.shape[1])))]
    cosine = truth.T @ unit
    best = max(permutations(range(unit.shape[1]), 3), key=lambda p: abs(cosine[range(3), p]).sum())
    return unit[:, best] * np.sign(cosine[range(3), best]), abs(cosine[range(3), best]).mean()


# --- compute ------------------------------------------------------------
X, emission, excitation = make_data()
cp_error, (A, B, C) = cp_als(X, RANK, SWEEPS)
model = np.einsum("ir,jr,kr->ijk", A, B, C)
ranks = range(1, 7)
errors = {"CP": [cp_als(X, r, 80, starts=2)[0] for r in ranks],
          "Tucker": [relative_error(X, tucker(X, r)) for r in ranks],
          "tensor train": [relative_error(X, tensor_train(X, r)) for r in ranks]}
spectra = {"CP": (B, C), "flattened SVD": (leading(X, 1, RANK), leading(X, 2, RANK))}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(3, 3, figsize=(9.5, 8.2), layout="constrained", height_ratios=[1, 1.1, 1.1])
peak = X[BOTTLE].max()
for a, image, title, style in [(ax[0, 0], X, "measured", dict(vmin=0, vmax=peak)),
                               (ax[0, 1], model, f"CP model, {RANK} parts", dict(vmin=0, vmax=peak)),
                               (ax[0, 2], X - model, "left over", dict(vmin=-0.5 * peak, vmax=0.5 * peak, cmap="RdBu_r"))]:
    a.imshow(image[BOTTLE].T, origin="lower", aspect="auto", **style)
    a.set(title=title, xlabel="emission", xticks=[], yticks=[])
    a.grid(False)
ax[0, 0].set_ylabel("excitation")
match = {}
for row, (name, pair) in enumerate(spectra.items(), 1):
    scores = []
    for col, (found, truth, label) in enumerate([(pair[0], emission, "emission"), (pair[1], excitation, "excitation")]):
        matched, score = align(found, truth)
        scores.append(score)
        for r in range(3):
            ax[row, col].plot(truth[:, r], color=f"C{r}", lw=6, alpha=0.25)
            ax[row, col].plot(matched[:, r], color=f"C{r}", lw=2)
        ax[row, col].set(title=f"{label} spectra, {name}", xticks=[], ylim=(-0.6, 0.75))
    match[name] = np.mean(scores)
gs = ax[1, 2].get_gridspec()
ax[1, 2].remove(), ax[2, 2].remove()
curve = fig.add_subplot(gs[1:, 2])
for (name, e), marker in zip(errors.items(), "os^"):
    curve.plot(ranks, e, marker=marker, color=dict(zip(errors, ["C6", "C4", "C3"]))[name], label=name)
curve.axhline(NOISE / np.sqrt(1 + NOISE**2), color="0.4", ls="--", label="noise level")
curve.set(title="relative error", xlabel="rank R", ylim=(0, None))
curve.legend()

R = RANK
print(f"CP relative error with {R} parts     {cp_error:.4f}")
for name, score in match.items():
    print(f"match with true spectra, {name:<14}{score:.3f}")
print(f"numbers stored: full {X.size}, CP {R * (I + J + K)}, Tucker {R * (I + J + K) + R**3}, "
      f"tensor train {I * R + R * J * R + R * K}")
for name, e in errors.items():
    print(f"error for R = 1..6, {name:<13}", " ".join(f"{v:.3f}" for v in e))
plt.show()
