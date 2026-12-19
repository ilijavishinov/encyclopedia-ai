"""Implicit feedback and weighted alternating least squares (ALS).

Learns taste from play counts alone: every cell of the table gets a preference
(played or not) and a confidence that grows with the number of plays.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EMPTY_CELLS = "weak no"  # weak no (weighted ALS), ignored (fit only the cells with plays)
ALPHA = 2.0              # how much more one play counts than silence
K = 3                    # length of the user and song vectors
LAMBDA = 1.0             # regularisation
SWEEPS = 10
USER = 5                 # whose recommendations are drawn
SEED = 1
USERS, SONGS, GENRES, TOP = 80, 40, 3, 5

rng = np.random.default_rng(SEED)

# --- a toy world: hidden taste, uneven exposure, noisy play counts -------
taste = rng.normal(size=(USERS, GENRES))
genre = np.eye(GENRES)[np.arange(SONGS) * GENRES // SONGS] + rng.normal(0, 0.15, (SONGS, GENRES))
quality = rng.normal(0, 0.35, SONGS)
likes = taste @ genre.T + quality + rng.normal(0, 0.3, (USERS, SONGS)) > 0.6
exposure = 1 / (1 + np.exp(0.4 - 1.5 * quality - rng.normal(0, 0.4, SONGS)))
heard = rng.random((USERS, SONGS)) < exposure
accident = rng.random((USERS, SONGS)) < 0.15      # a song you do not like is sometimes played once
plays = np.where(heard & likes, 1 + rng.poisson(4, (USERS, SONGS)), (heard & accident).astype(int))


def solve_side(fixed, counts, alpha, only_plays):
    """One weighted ridge regression per row of counts, with the other side's vectors fixed."""
    eye = LAMBDA * np.eye(K)
    gram = np.zeros((K, K)) if only_plays else fixed.T @ fixed     # shared by all rows: computed once
    result = np.zeros((len(counts), K))
    for a, r in enumerate(counts):
        j = np.flatnonzero(r)                     # only the few cells with plays need extra work
        B = fixed[j]
        confidence = np.ones(len(j)) if only_plays else 1 + alpha * r[j]
        extra = confidence if only_plays else confidence - 1
        result[a] = np.linalg.solve(gram + (B.T * extra) @ B + eye, B.T @ confidence)
    return result


def als(alpha, only_plays=False, sweeps=SWEEPS):
    """Alternate between users and songs. Returns the score table after every sweep."""
    start = np.random.default_rng(0)
    Y = start.normal(0.1, 0.1, (SONGS, K))
    tables = []
    for _ in range(sweeps):
        X = solve_side(Y, plays, alpha, only_plays)
        Y = solve_side(X, plays.T, alpha, only_plays)
        tables.append(X @ Y.T)
    return tables


def precision(scores):
    """Of the TOP best-scored songs a user never played, how many would they really like?"""
    new = np.where(plays > 0, -np.inf, scores)
    top = np.argsort(-new, axis=1)[:, :TOP]
    hidden_likes = likes & (plays == 0)
    users = hidden_likes.any(1)
    return np.take_along_axis(hidden_likes, top, 1)[users].mean()


# --- compute ------------------------------------------------------------
only = EMPTY_CELLS == "ignored"
history = als(ALPHA, only)
S = history[-1]
alphas = 10 ** np.linspace(-1.5, 2.5, 17)
by_alpha = [precision(als(a)[-1]) for a in alphas]
ignored = precision(als(0, only_plays=True)[-1])
popular = precision(np.tile((plays > 0).sum(0), (USERS, 1)).astype(float))
users = (likes & (plays == 0)).any(1)
chance = np.mean([likes[u][plays[u] == 0].mean() for u in np.flatnonzero(users)])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["plays", "score"], ["rank", "rank"], ["alpha", "sweeps"]], figsize=(9, 10),
                             height_ratios=[1.7, 0.9, 1], layout="constrained")
ax["plays"].imshow(np.where(plays > 0, plays, np.nan), vmin=-2, vmax=9, aspect="auto")
ax["plays"].set(title="play counts (white = never played)", xlabel="song", ylabel="user")
image = ax["score"].imshow(S, vmin=0, vmax=1.1, aspect="auto")
ax["score"].set(title=f"scores after {SWEEPS} sweeps", xlabel="song")
fig.colorbar(image, ax=ax["score"])
for key in ("plays", "score"):
    ax[key].axhspan(USER - 0.5, USER + 0.5, fill=False, ec="C1", lw=2)
    ax[key].grid(False)

order = [i for i in np.argsort(-S[USER]) if plays[USER, i] == 0]
good = likes[USER, order]
ax["rank"].axvspan(-0.5, TOP - 0.5, color="C1", alpha=0.12, label="recommended")
ax["rank"].bar(np.flatnonzero(good), S[USER, order][good], color="C2", label="would like it")
ax["rank"].bar(np.flatnonzero(~good), S[USER, order][~good], color="0.7", label="would not")
ax["rank"].set(title=f"user {USER}: songs never played, best score first", ylabel="score", xticks=[])
ax["rank"].legend(ncols=3)

ax["alpha"].semilogx(alphas, by_alpha, lw=2, label="weighted ALS")
ax["alpha"].axhline(ignored, color="C6", ls="--", label="empty cells ignored")
ax["alpha"].axhline(popular, color="C3", label="most popular")
ax["alpha"].axhline(chance, color="0.5", ls=":", label="random")
if not only:
    ax["alpha"].plot(ALPHA, precision(S), "o", color="C0", ms=8)
ax["alpha"].set(title="effect of the confidence α", xlabel="α", ylabel=f"precision@{TOP}", ylim=(0, None))
ax["alpha"].legend()
ax["sweeps"].plot(range(1, SWEEPS + 1), [precision(t) for t in history], "o-")
ax["sweeps"].set(title="precision after each sweep", xlabel="sweep", ylim=(0, None))

print(f"cells with plays       {(plays > 0).sum()} of {plays.size}")
print(f"precision@{TOP} (now)      {precision(S):.1%}")
print(f"  empty cells ignored  {ignored:.1%}")
print(f"  most popular songs   {popular:.1%}")
print(f"  random songs         {chance:.1%}")
print(f"best α on the grid     {alphas[int(np.argmax(by_alpha))]:.2g} ({max(by_alpha):.1%})")
print(f"user {USER}: good tips      {good[:TOP].sum()} of {TOP}")
plt.show()
