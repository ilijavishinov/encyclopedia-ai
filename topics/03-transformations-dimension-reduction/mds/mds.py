"""Classical multidimensional scaling (MDS).

Rebuilds a map of European cities from nothing but the table of distances
between them.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
METRIC = "flat"      # flat (distances on a flat map), sphere (great-circle distances)
NOISE = 0            # noise on every distance, in percent (0 to 40)
ALIGN = True         # rotate / mirror the result onto the true map
SEED = 0

CITIES = {           # latitude, longitude in degrees
    "Lisbon": (38.7, -9.1), "Madrid": (40.4, -3.7), "Paris": (48.9, 2.35), "London": (51.5, -0.13),
    "Dublin": (53.3, -6.3), "Amsterdam": (52.4, 4.9), "Berlin": (52.5, 13.4), "Rome": (41.9, 12.5),
    "Vienna": (48.2, 16.4), "Warsaw": (52.2, 21.0), "Stockholm": (59.3, 18.1), "Oslo": (59.9, 10.8),
    "Athens": (37.98, 23.7), "Budapest": (47.5, 19.0), "Helsinki": (60.2, 24.9), "Bucharest": (44.4, 26.1),
    "Barcelona": (41.4, 2.2), "Zurich": (47.4, 8.5), "Kyiv": (50.45, 30.5), "Istanbul": (41.0, 28.98),
}
EARTH = 6371         # radius in km
lat, lon = np.radians(list(CITIES.values())).T
n = len(CITIES)


def flat_map():
    """Simple projection: degrees of longitude are shorter in the north, as they are at 50 degrees."""
    return EARTH * np.c_[lon * np.cos(np.radians(50)), lat]


def pairwise(X):
    return np.sqrt(((X[:, None] - X[None])**2).sum(-1))


def great_circle():
    north, east = lat[:, None], lon[:, None]
    cosine = np.sin(lat) * np.sin(north) + np.cos(lat) * np.cos(north) * np.cos(lon - east)
    D = EARTH * np.arccos(np.clip(cosine, -1, 1))
    np.fill_diagonal(D, 0)
    return D


def classical_mds(D, dims=2):
    """Distances -> inner products (double centring) -> coordinates (top eigenvectors)."""
    J = np.eye(n) - 1 / n
    B = -0.5 * J @ D**2 @ J
    values, vectors = np.linalg.eigh(B)
    values, vectors = values[::-1], vectors[:, ::-1]
    return vectors[:, :dims] * np.sqrt(np.maximum(values[:dims], 0)), values


def procrustes(Y, target):
    """The rotation or mirror image of Y that lies closest to the target."""
    centre = target.mean(0)
    U, _, Vt = np.linalg.svd(Y.T @ (target - centre))
    return Y @ U @ Vt + centre


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
X_true = flat_map()
D = pairwise(X_true) if METRIC == "flat" else great_circle()
factor = np.triu(np.maximum(0.05, 1 + NOISE / 100 * rng.normal(size=(n, n))), 1)
D = D * (factor + factor.T)                          # the table stays symmetric
Y, values = classical_mds(D)
if ALIGN:
    Y = procrustes(Y, X_true)
pairs = np.triu_indices(n, 1)
stress = np.sqrt(np.sum((D - pairwise(Y))[pairs]**2) / np.sum(D[pairs]**2))
negative = values < -1e-6 * values[0]

# --- draw ---------------------------------------------------------------
fig, (ax, bars) = plt.subplots(2, 1, figsize=(8.5, 9), height_ratios=[3, 1], layout="constrained")
if ALIGN:
    for found, true in zip(Y, X_true):
        ax.plot(*np.c_[found, true], color="0.6", lw=1)
    ax.scatter(*X_true.T, s=60, facecolor="none", edgecolor="0.4", label="true position (projected)")
ax.scatter(*Y.T, s=26, color="C0", label="MDS reconstruction")
for name, point in zip(CITIES, Y):
    ax.annotate(name, point, xytext=(7, 4), textcoords="offset points", fontsize=8.5)
ax.set(title=f"map rebuilt from {METRIC} distances, {NOISE}% noise (stress {stress:.4f})",
       xlabel="km", ylabel="km", aspect="equal")
ax.margins(x=0.09, y=0.06)
ax.legend(loc="upper left")

colors = np.where(negative, "C7", np.where(np.arange(n) < 2, "C0", "0.7"))
bars.bar(np.arange(1, n + 1), values / 1e6, 0.7, color=colors)
bars.axhline(0, color="k", lw=0.8)
bars.set(title="eigenvalues of B: blue = used, red = negative (the table fits in no flat space)",
         xlabel="rank", ylabel="million km²", xticks=range(1, n + 1))

print(f"distance table         {METRIC}, {NOISE}% noise, {n} cities")
print(f"Kruskal stress         {stress:.4f}")
print(f"variance in 2 dims     {values[:2].sum() / abs(values).sum():.1%}")
print(f"negative eigenvalues   {negative.sum()} of {n}")
D_map = pairwise(Y)
if stress > 1e-9:
    i, j = np.unravel_index(np.argmax(abs(D - D_map)), D.shape)
    names = list(CITIES)
    print(f"worst distance         {names[i]} - {names[j]}: table {D[i, j]:.0f} km, map {D_map[i, j]:.0f} km")
plt.show()
