"""Matrix factorization for recommendations, fitted by alternating least squares (ALS).

Simulates a users x items rating table with three hidden taste factors, hides most of it,
and learns short user and item vectors whose dot products fill in the missing cells.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
OBSERVED = 0.35      # fraction of the ratings that is known
RANK = 3             # length k of the user and item vectors
LOG10_LAMBDA = 0.0   # strength of the regularisation, -2 to 1.5
SWEEPS = 40
SEED = 3
USERS, ITEMS, TRUE_RANK, MIDDLE, NOISE = 40, 25, 3, 3, 0.3


def make_ratings(rng):
    """Ratings from 1 to 5: middle + taste match + noise. The mask marks the known cells."""
    taste, content = rng.normal(size=(USERS, TRUE_RANK)), rng.normal(size=(ITEMS, TRUE_RANK))
    ratings = MIDDLE + 0.8 * taste @ content.T + rng.normal(0, NOISE, (USERS, ITEMS))
    return np.clip(ratings, 1, 5), rng.random((USERS, ITEMS)) < OBSERVED


def solve_rows(ratings, known, other, lam):
    """One small ridge regression per row: predict its known ratings from the other side's vectors."""
    result = np.zeros((len(ratings), other.shape[1]))
    for row, (r, k) in enumerate(zip(ratings, known)):
        V = other[k]
        result[row] = np.linalg.solve(V.T @ V + lam * np.eye(V.shape[1]), V.T @ (r[k] - MIDDLE))
    return result


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


# --- train --------------------------------------------------------------
rng = np.random.default_rng(SEED)
R, known = make_ratings(rng)
P, Q = rng.normal(0, 0.3, (USERS, RANK)), rng.normal(0, 0.3, (ITEMS, RANK))
history = []
for _ in range(SWEEPS):
    P = solve_rows(R, known, Q, 10**LOG10_LAMBDA)          # items fixed, solve for the users
    Q = solve_rows(R.T, known.T, P, 10**LOG10_LAMBDA)      # users fixed, solve for the items
    prediction = np.clip(MIDDLE + P @ Q.T, 1, 5)
    history.append((rmse(prediction[known], R[known]), rmse(prediction[~known], R[~known])))
guess = rmse(R[known].mean(), R[~known])                   # always predict the average known rating

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["known", "predicted", "truth"], ["curve"] * 3], figsize=(9.5, 8),
                             height_ratios=[2, 1], layout="constrained")
for name, table, title in [("known", np.where(known, R, np.nan), "known ratings (grey = missing)"),
                           ("predicted", prediction, f"predicted with rank {RANK}"), ("truth", R, "all true ratings")]:
    ax[name].set_facecolor("0.88")
    image = ax[name].imshow(table, vmin=1, vmax=5, aspect="auto")
    ax[name].set(title=title, xlabel=f"{ITEMS} items", xticks=[], yticks=[])
    ax[name].grid(False)
ax["known"].set_ylabel(f"{USERS} users")
fig.colorbar(image, ax=ax["truth"], label="rating")
sweeps = np.arange(1, SWEEPS + 1)
ax["curve"].plot(sweeps, np.array(history), label=["train RMSE (known cells)", "test RMSE (hidden cells)"])
ax["curve"].axhline(guess, color="0.5", lw=1, label="always guess the average")
ax["curve"].axhline(NOISE, color="0.5", ls="--", lw=1, label=f"noise level {NOISE}")
ax["curve"].set(xlabel="ALS sweep", ylabel="RMSE", ylim=(0, 1.1 * max(guess, np.max(history))))
ax["curve"].legend(loc="upper center", ncols=4, bbox_to_anchor=(0.5, -0.2))

print(f"known ratings       {known.sum()} of {USERS * ITEMS}")
print(f"parameters          {RANK * (USERS + ITEMS)} = rank {RANK} x ({USERS} users + {ITEMS} items)")
print(f"train RMSE          {history[-1][0]:.3f}")
print(f"test RMSE           {history[-1][1]:.3f} (after one sweep: {history[0][1]:.3f})")
print(f"guess the average   {guess:.3f}")
plt.show()
