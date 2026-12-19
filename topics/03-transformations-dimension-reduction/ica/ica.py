"""Independent component analysis (ICA) with FastICA.

Two microphones each record a mix of two sources. ICA recovers the sources by
looking for the directions in which the recordings look least Gaussian.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SOURCE_1 = "sine"      # sine, sawtooth, square, laplace (spiky noise), gaussian
SOURCE_2 = "sawtooth"
ANGLE_1 = 25           # direction of source 1 in the (mic 1, mic 2) plane, in degrees
ANGLE_2 = 70           # direction of source 2; must differ from ANGLE_1
SEED = 5

N = 600
rng = np.random.default_rng(SEED)


def standardize(v):
    return (v - v.mean()) / v.std()


def source(kind, j):
    """A signal with mean 0 and variance 1; j = 0 or 1 gives the two sources different phases."""
    t = np.arange(N) / N
    if kind == "sine":
        s = np.sin(2 * np.pi * 5 * t + j)
    elif kind == "sawtooth":
        s = 2 * ((7 * t + 0.3 * j) % 1) - 1
    elif kind == "square":
        s = np.where(np.sin(2 * np.pi * 3.3 * t + 1 + j) >= 0, 1.0, -1.0)
    else:
        s = rng.laplace(size=N) if kind == "laplace" else rng.normal(size=N)
    return standardize(s)


def direction(degrees):
    return np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])


def whiten(X):
    """Rotate to the PCA axes and divide by the standard deviations: covariance = identity."""
    Xc = X - X.mean(1, keepdims=True)
    variances, axes = np.linalg.eigh(Xc @ Xc.T / N)
    W = axes.T / np.sqrt(np.maximum(variances, 1e-9))[:, None]
    return W @ Xc, axes * np.sqrt(np.maximum(variances, 0))


def fast_ica(Z):
    """Newton steps towards the most non-Gaussian direction w of the whitened data Z."""
    w = direction(np.degrees(0.3))
    for steps in range(1, 201):
        y = w @ Z
        new = Z @ np.tanh(y) / N - np.mean(1 - np.tanh(y)**2) * w
        new /= np.linalg.norm(new)
        converged = abs(abs(new @ w) - 1) < 1e-10     # the same line; the sign may flip
        w = new
        if converged:
            break
    # in two dimensions the other component must be the perpendicular direction
    return np.array([w, [-w[1], w[0]]]), steps


def negentropy(y):
    """Distance from Gaussian: (E[log cosh y] - the same average for a standard normal)^2."""
    grid = np.linspace(-8, 8, 4001)
    gaussian = np.exp(-grid**2 / 2) / np.sqrt(2 * np.pi)
    return (np.log(np.cosh(y)).mean() - np.sum(np.log(np.cosh(grid)) * gaussian) * (grid[1] - grid[0]))**2


def excess_kurtosis(v):
    return np.mean(standardize(v)**4) - 3             # 0 for a Gaussian


# --- compute ------------------------------------------------------------
S = np.array([source(SOURCE_1, 0), source(SOURCE_2, 1)])
A = np.column_stack([direction(ANGLE_1), direction(ANGLE_2)])
X = A @ S                                             # the two recordings
Z, pca_axes = whiten(X)
W, steps = fast_ica(Z)
S_hat = W @ Z

# order and sign cannot be known: match them to the true sources, only for the plot
match = S_hat @ S.T / N
if abs(match[0, 0]) + abs(match[1, 1]) < abs(match[0, 1]) + abs(match[1, 0]):
    S_hat, W = S_hat[::-1], W[::-1]
signs = np.where((S_hat * S).mean(1) < 0, -1, 1)
S_hat = S_hat * signs[:, None]

angles = np.arange(0, 180.5, 1)
interest = np.array([negentropy(direction(a) @ Z) for a in angles])

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["time", "time"], ["mix", "J"]], figsize=(9, 8.5), height_ratios=[1.1, 1],
                             layout="constrained")
rows = [(S[0], "source 1", "C0"), (S[1], "source 2", "C1"), (X[0], "mic 1", "C3"), (X[1], "mic 2", "C3"),
        (S_hat[0], "recovered 1", "C0"), (S_hat[1], "recovered 2", "C1")]
for k, (signal, _, color) in enumerate(rows):
    ax["time"].plot(signal / abs(signal).max() - 2.5 * k, color=color, lw=1.3)
ax["time"].set(title="two sources, two recordings, two recovered sources", xlabel="time", xlim=(0, N),
               yticks=-2.5 * np.arange(6), yticklabels=[name for _, name, _ in rows])

ax["mix"].scatter(*X[:, ::2], s=6, color="C3", alpha=0.6, label="recordings")
for k in range(2):
    ax["mix"].annotate("", 2.6 * A[:, k], (0, 0), arrowprops=dict(arrowstyle="-|>", color="C1", lw=2.4))
    ax["mix"].plot(*np.outer(pca_axes[:, k], [-1.6, 1.6]), "--", color="0.5", label=None if k else "PCA axes")
ax["mix"].plot([], [], color="C1", lw=2.4, label="true source directions")
ax["mix"].set(xlabel="mic 1", ylabel="mic 2", xlim=(-3.5, 3.5), ylim=(-3.5, 3.5), aspect="equal")
ax["mix"].legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncols=3, columnspacing=1, handlelength=1.4)

ax["J"].plot(angles, interest, color="C2", lw=2)
for k in range(2):
    found = np.degrees(np.arctan2(W[k, 1], W[k, 0])) % 180
    ax["J"].axvline(found, color=f"C{k}", ls="--", label=f"found: recovered {k + 1}")
ax["J"].set(title="how non-Gaussian is each direction?", xlabel="direction in the whitened data (degrees)",
            ylabel="negentropy J", xlim=(0, 180), ylim=(0, None), xticks=[0, 45, 90, 135, 180])
ax["J"].legend(frameon=True, framealpha=1, edgecolor="none")

print(f"sources                   {SOURCE_1}, {SOURCE_2}")
print(f"FastICA                   {steps} steps")
for k in range(2):
    print(f"|corr(recovered {k + 1}, s{k + 1})|   {abs(np.mean(standardize(S_hat[k]) * S[k])):.3f}")
print(f"excess kurtosis s1, s2    {excess_kurtosis(S[0]):.2f}, {excess_kurtosis(S[1]):.2f}")
print(f"excess kurtosis of mic 1  {excess_kurtosis(X[0]):.2f}")
plt.show()
