"""Cold start: from a content-based guess to learning from ratings.

A new film has a genre tag but no ratings. Compares three estimates of its
place in taste space as ratings arrive: the genre average only, the ratings
only, and the Bayesian combination of both.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

# --- knobs (same as on the page) ---------------------------------------
RATINGS = 3           # ratings of the new film so far (0 to 25)
GENRE = 0             # tag of the new film: 0 to 4
SPREAD = 0.6          # how much films of the same genre differ
NOISE = 1.0           # noise of one rating (stars)
FIRST_VIEWERS = "random"   # random, fans (highest predicted rating), informative (reduce uncertainty most)
SEED = 6
NAMES, COLORS = ["sci-fi", "action", "comedy", "romance", "drama"], ["C6", "C7", "C3", "C4", "C2"]
USERS, N_MAX, FILMS = 150, 25, 150

rng = np.random.default_rng(SEED)

# --- the known world: users, and 60 films that already have many ratings ---
direction = rng.uniform(0, 2 * np.pi, USERS)
users = rng.uniform(0.6, 1, (USERS, 1)) * np.c_[np.cos(direction), np.sin(direction)]
corner = np.arange(5) * 2 * np.pi / 5 + 0.5
centres = 1.6 * np.c_[np.cos(corner), np.sin(corner)]
genre = np.arange(60) % 5
films = centres[genre] + rng.normal(0, SPREAD, (60, 2))

genre_mean = np.array([films[genre == g].mean(0) for g in range(5)])
within = ((films - genre_mean[genre])**2).sum() / (2 * (60 - 5))      # variance inside a genre
content_prior = [(m, within * np.eye(2)) for m in genre_mean]         # "like the other films of its genre"
vague_prior = (films.mean(0), np.cov(films.T))                        # "like any film"


def posterior(prior, P, y):
    """Bayesian linear regression: combine a Gaussian guess with ratings y = P @ q + noise."""
    mean, cov = prior
    precision = np.linalg.inv(cov) + P.T @ P / NOISE**2
    new_cov = np.linalg.inv(precision)
    return new_cov @ (np.linalg.solve(cov, mean) + P.T @ y / NOISE**2), new_cov


def error(estimate, q):
    """RMSE of the predicted ratings over all users."""
    return np.sqrt(np.mean((users @ (estimate - q))**2))


def launch(q, g, rng):
    """Ratings arrive one at a time. Returns both posteriors after 0, 1, ..., N_MAX ratings."""
    order, raters, y, steps = rng.permutation(USERS), [], [], []
    for n in range(N_MAX + 1):
        P = users[raters].reshape(-1, 2)
        hybrid, ratings_only = [posterior(prior, P, np.array(y)) for prior in (content_prior[g], vague_prior)]
        steps.append((hybrid, ratings_only))
        if FIRST_VIEWERS == "random":
            u = order[n]
        else:
            mean, cov = hybrid
            value = users @ mean if FIRST_VIEWERS == "fans" else ((users @ cov) * users).sum(1)
            value[raters] = -np.inf                                   # everybody rates only once
            u = int(value.argmax())
        raters.append(u)
        y.append(users[u] @ q + rng.normal(0, NOISE))
    return steps, np.array(raters[:N_MAX]), np.array(y[:N_MAX])


# --- average over many new films ----------------------------------------
squared, liked = np.zeros((3, N_MAX + 1)), 0
for i in range(FILMS):
    g = i % 5
    q = centres[g] + rng.normal(0, SPREAD, 2)
    steps, raters, _ = launch(q, g, rng)
    squared[0] += error(genre_mean[g], q)**2
    squared[1] += [error(ratings_only[0], q)**2 for _, ratings_only in steps]
    squared[2] += [error(hybrid[0], q)**2 for hybrid, _ in steps]
    liked += np.mean(users[raters[:10]] @ q > 0)
average = np.sqrt(squared / FILMS)

# --- one film in detail -------------------------------------------------
new_film = centres[GENRE] + SPREAD * np.array([0.75, -0.95])
steps, raters, y = launch(new_film, GENRE, np.random.default_rng(2))
hybrid, ratings_only = steps[RATINGS]

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), width_ratios=[1.15, 1], layout="constrained")
for g in range(5):
    left.scatter(*films[genre == g].T, s=12, color=COLORS[g], alpha=1 if g == GENRE else 0.5, label=NAMES[g])
for u, stars in zip(raters[:RATINGS], y):
    color = "C7" if stars > 0 else "C0"
    left.annotate("", 1.3 * users[u], (0, 0), arrowprops={"arrowstyle": "->", "color": color})
for (mean, cov), color, name in [(content_prior[GENRE], COLORS[GENRE], "content guess"),
                                 (ratings_only, "C1", "ratings only"), (hybrid, "C0", "hybrid")]:
    size, axes = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(axes[1, 0], axes[0, 0]))
    left.add_patch(Ellipse(mean, *(4 * np.sqrt(size)), angle=angle, fill=False, color=color, lw=2,
                           ls="-" if name == "hybrid" else "--"))     # 2 standard deviations
    left.plot(*mean, "o", color=color, ms=9, label=name)
left.plot(*new_film, "kx", ms=11, mew=3, label="the new film")
left.set(title=f"taste space after {RATINGS} ratings (arrows: raters, red = liked it)", aspect="equal",
         xlabel="taste dimension 1", ylabel="taste dimension 2", xlim=(-3.3, 3.3), ylim=(-3.1, 3.1))
left.legend(ncols=2, loc="lower left")
for curve, name, color, style in zip(average, ["content only", "ratings only", "hybrid"],
                                     [COLORS[GENRE], "C1", "C0"], ["--", "-", "-"]):
    right.plot(curve, style, color=color, lw=2.3, label=name)
right.axvline(RATINGS, color="0.6", ls=":")
right.set(title=f"average error over {FILMS} new films", xlabel="number of ratings",
          ylabel="rating error (RMSE)", ylim=(0, None), xlim=(0, N_MAX))
right.legend()

print("average error         content   ratings only   hybrid")
for n in (0, 3, 10, 25):
    print(f"after {n:>2} ratings {average[0, n]:>12.2f}{average[1, n]:>15.2f}{average[2, n]:>9.2f}")
print(f"first 10 viewers who like the film: {liked / FILMS:.0%} ({FIRST_VIEWERS})")
print(f"film on the left: content {error(genre_mean[GENRE], new_film):.2f}, "
      f"ratings only {error(ratings_only[0], new_film):.2f}, hybrid {error(hybrid[0], new_film):.2f}")
plt.show()
