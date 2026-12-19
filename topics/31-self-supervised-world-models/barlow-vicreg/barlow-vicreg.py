"""Barlow Twins and VICReg: no negatives, only statistics of the batch.

A small network is trained so that every output agrees between two views of an
image, varies between images, and does not copy the other outputs.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
OBJECTIVE = "barlow"   # barlow (cross-correlation -> identity), vicreg (variance + invariance + covariance)
REDUNDANCY = 1.0       # weight of the "do not copy" term, 0 to 3 (times lambda = 0.1 or nu = 10)
DIMENSIONS = 6         # size D of the embedding, 2 to 8
BATCH = 64
STEPS = 1500
LEARNING_RATE = 0.005
SEED = 1

rng = np.random.default_rng(SEED)
angles = 2 * np.pi * np.arange(4) / 4 + 0.4
rotation = np.linalg.qr(rng.normal(size=(8, 8)))[0]    # mixes all 8 inputs


def two_views(n):
    """Four factors survive the augmentation: a 2-D shape that depends on the class and two style
    numbers. The shape is disturbed more than the style. Four more inputs are pure noise."""
    c = rng.integers(0, 4, n)
    factors = np.c_[np.cos(angles[c]), np.sin(angles[c]), np.zeros((n, 2))]
    factors += rng.normal(0, [0.3, 0.3, 0.8, 0.8], (n, 4))
    disturbed = [factors + rng.normal(0, [0.25, 0.25, 0.05, 0.05], (n, 4)) for _ in range(2)]
    view_a, view_b = [np.c_[view, rng.normal(size=(n, 4))] @ rotation.T for view in disturbed]
    return view_a, view_b, c


def standardise(Z):
    sd = np.sqrt(Z.var(0) + 1e-6)
    return (Z - Z.mean(0)) / sd, sd


def barlow(ZA, ZB):
    """Loss terms and gradients for both batches of embeddings."""
    n, lam = len(ZA), 0.1 * REDUNDANCY
    (HA, sA), (HB, sB) = standardise(ZA), standardise(ZB)
    C = HA.T @ HB / n                                  # cross-correlation between the views
    diagonal, I = np.diag(C), np.eye(len(C))
    dC = np.where(I == 1, -2 * (1 - C), 2 * lam * C)   # push the diagonal to 1, the rest to 0

    def through_standardise(dH, H, sd):                # the batch mean and spread depend on Z too
        return (dH - dH.mean(0) - H * (dH * H).mean(0)) / sd
    terms = {"invariance (diagonal)": ((1 - diagonal)**2).sum(),
             "redundancy (off-diagonal)": lam * ((C**2).sum() - (diagonal**2).sum())}
    return terms, through_standardise(HB @ dC.T / n, HA, sA), through_standardise(HA @ dC / n, HB, sB)


def vicreg(ZA, ZB):
    n, D = ZA.shape
    terms = {"invariance": 25 * ((ZA - ZB)**2).sum(1).mean(), "variance hinge": 0, "covariance": 0}
    grads = [50 * (ZA - ZB) / n, 50 * (ZB - ZA) / n]
    for Z, dZ in zip((ZA, ZB), grads):
        centred = Z - Z.mean(0)
        cov = centred.T @ centred / (n - 1)
        sd = np.sqrt(np.diag(cov) + 1e-4)
        off = cov - np.diag(np.diag(cov))
        terms["variance hinge"] += 25 * np.maximum(0, 1 - sd).mean()
        terms["covariance"] += 10 * REDUNDANCY * (off**2).sum() / D
        dZ -= 25 * (sd < 1) * centred / (D * (n - 1) * sd)
        dZ += 10 * REDUNDANCY * 4 * centred @ off / (D * (n - 1))
    return terms, *grads


# --- the network: 8 inputs, 32 tanh neurons, D outputs, trained with Adam
weights = [rng.normal(0, 8**-0.5, (8, 32)), np.zeros(32),
           rng.normal(0, 32**-0.5, (32, DIMENSIONS)), np.zeros(DIMENSIONS)]
m, v = [0 * w for w in weights], [0 * w for w in weights]


def forward(X):
    H = np.tanh(X @ weights[0] + weights[1])
    return H, H @ weights[2] + weights[3]


def evaluate():
    """Correlation matrices on held-out images, effective rank, accuracy of a nearest-class-mean probe."""
    HA, HB = [standardise(forward(X)[1])[0] for X in (test_A, test_B)]
    R, C = HA.T @ HA / len(HA), HA.T @ HB / len(HA)
    eigenvalues = np.linalg.eigvalsh(R)[::-1].clip(1e-12)
    p = eigenvalues / eigenvalues.sum()
    means = np.array([HA[:200][test_class[:200] == c].mean(0) for c in range(4)])
    nearest = ((HA[200:, None] - means)**2).sum(2).argmin(1)
    return {"R": R, "C": C, "eigenvalues": eigenvalues, "rank": np.exp(-p @ np.log(p)),
            "probe": np.mean(nearest == test_class[200:])}


test_A, test_B, test_class = two_views(400)
loss, history = {"barlow": barlow, "vicreg": vicreg}[OBJECTIVE], []
for step in range(1, STEPS + 1):
    X = np.r_[two_views(BATCH)[:2]]                    # view A of all images, then view B
    H, Z = forward(X)
    terms, dZA, dZB = loss(Z[:BATCH], Z[BATCH:])
    history.append(list(terms.values()))
    dZ = np.r_[dZA, dZB]
    dH = dZ @ weights[2].T * (1 - H**2)
    for w, g, mi, vi in zip(weights, [X.T @ dH, dH.sum(0), H.T @ dZ, dZ.sum(0)], m, v):
        mi += 0.1 * (g - mi)
        vi += 0.001 * (g**2 - vi)
        w -= LEARNING_RATE * (mi / (1 - 0.9**step)) / (np.sqrt(vi / (1 - 0.999**step)) + 1e-8)
result = evaluate()

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["matrix", "spectrum"], ["loss", "loss"]], figsize=(9, 7),
                             height_ratios=[1.5, 1], layout="constrained")
matrix = result["C" if OBJECTIVE == "barlow" else "R"]
ax["matrix"].imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
for (i, j), value in np.ndenumerate(matrix):
    ax["matrix"].text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=9,
                      color="w" if value > 0.6 else "k")
title = "cross-correlation C (view A x view B)" if OBJECTIVE == "barlow" else "correlations within one view"
ax["matrix"].set(title=title, xticks=[], yticks=[])
ax["matrix"].grid(False)
ax["spectrum"].bar(range(1, DIMENSIONS + 1), result["eigenvalues"], 0.7)
ax["spectrum"].axhline(1, color="k", lw=1, ls="--", label="1 = perfectly decorrelated")
ax["spectrum"].set(title=f"spectrum: effective rank {result['rank']:.2f} of {DIMENSIONS}",
                   xlabel="eigen-direction (sorted)", ylabel="eigenvalue of the correlation matrix")
ax["spectrum"].legend()
for values, name in zip(np.transpose(history), terms):
    ax["loss"].semilogy(values.clip(1e-4), lw=1, label=name)
ax["loss"].set(title="the terms of the loss", xlabel="training step")
ax["loss"].legend(loc="center left", bbox_to_anchor=(1, 0.5))

off_diagonal = abs(result["R"][~np.eye(DIMENSIONS, dtype=bool)]).mean()
print(f"objective                     {OBJECTIVE}, redundancy weight {REDUNDANCY}, D = {DIMENSIONS}")
print(f"class probe                   {result['probe']:.1%}   (chance 25%)")
print(f"effective rank                {result['rank']:.2f} of {DIMENSIONS}")
print(f"mean |off-diagonal corr.|     {off_diagonal:.2f}")
print(f"agreement between the views   {np.diag(result['C']).mean():.2f}")
plt.show()
