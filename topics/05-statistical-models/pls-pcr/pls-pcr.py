"""Partial least squares & principal component regression.

Predicts the sugar content of samples from 60 correlated wavelengths. Both
methods first squeeze the spectra into a few components, but choose them differently.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
K = 5               # number of components used in the bottom plot
SUGAR_SIGNAL = 0.3  # how strongly sugar shows up in the spectrum
INTERFERING = 5     # number of other causes (water, fat, baseline, ...), 1 to 6
NOISE = 0.03        # sensor noise
N = 30              # training samples
SEED = 9
P, K_MAX = 60, 12   # wavelengths, largest number of components

wavelength = np.linspace(0, 1, P)


def peak(center, width):
    return np.exp(-(wavelength - center)**2 / (2 * width**2))


CAUSES = np.array([1.0 * peak(0.25, 0.10), 0.8 * peak(0.72, 0.12), 0.5 * (0.4 + 0.6 * wavelength),
                   0.6 * peak(0.50, 0.07), 0.5 * peak(0.90, 0.06), 0.5 * peak(0.36, 0.05)])[:INTERFERING]
SUGAR = SUGAR_SIGNAL * peak(0.43, 0.045)


def simulate(n, rng):
    sugar = rng.normal(size=n)
    X = rng.normal(size=(n, INTERFERING)) @ CAUSES + np.outer(sugar, SUGAR) + rng.normal(0, NOISE, (n, P))
    return X, sugar


def component_regression(X, y, method):
    """Coefficients on the original wavelengths after 1, 2, ..., K_MAX components."""
    E = X.copy()                          # what is still unexplained in X
    W, loadings, Q, coefs = [], [], [], []
    for _ in range(K_MAX):
        if method == "PCR":               # direction of largest variance; ignores y
            w = np.linalg.svd(E, full_matrices=False)[2][0]
        else:                             # PLS: direction of largest covariance with y
            w = E.T @ y
            w /= np.linalg.norm(w)
        t = E @ w                         # score: one number per sample
        load = E.T @ t / (t @ t)
        E = E - np.outer(t, load)         # deflation: remove what this component explains
        W.append(w); loadings.append(load); Q.append(t @ y / (t @ t))
        # scores as weighted sums of the ORIGINAL features: T = X R with R = W (P'W)^-1
        R = np.array(W).T @ np.linalg.inv(np.array(loadings) @ np.array(W).T)
        coefs.append(R @ Q)
    return np.array(coefs)


def exact_error(beta, mean_x, mean_y):
    """Typical error on new samples, from the known recipe of the spectra (no test set needed)."""
    return np.sqrt((1 - beta @ SUGAR)**2 + ((CAUSES @ beta)**2).sum() + NOISE**2 * beta @ beta
                   + (mean_y - beta @ mean_x)**2)


# --- compute ------------------------------------------------------------
X, y = simulate(N, np.random.default_rng(SEED))
mean_x, mean_y = X.mean(0), y.mean()
coefs = {m: component_regression(X - mean_x, y - mean_y, m) for m in ("PCR", "PLS")}
errors = {m: np.array([exact_error(b, mean_x, mean_y) for b in B]) for m, B in coefs.items()}
cov = CAUSES.T @ CAUSES + np.outer(SUGAR, SUGAR) + NOISE**2 * np.eye(P)
best_possible = np.sqrt(1 - SUGAR @ np.linalg.solve(cov, SUGAR))

# --- draw ---------------------------------------------------------------
fig, (a, b, c) = plt.subplots(3, 1, figsize=(9, 9), layout="constrained")
norm = plt.Normalize(-abs(y).max(), abs(y).max())
for spectrum, sugar in zip(X, y):
    a.plot(wavelength, spectrum, color=plt.cm.coolwarm(norm(sugar)), lw=1.2)
fig.colorbar(plt.cm.ScalarMappable(norm, "coolwarm"), ax=a, label="sugar")
a.set(title=f"{N} training spectra", xlabel="wavelength", ylabel="signal")

k = np.arange(1, K_MAX + 1)
for m, color in [("PCR", "C1"), ("PLS", "C0")]:
    b.plot(k, errors[m], "o-", color=color, label=m)
    c.plot(wavelength, coefs[m][K - 1], color=color, label=m)
b.axhline(best_possible, color="C2", ls="--", label="best possible")
b.axhline(1, color="0.5", ls=":", label="always guessing the mean")
b.axvline(K, color="k", lw=0.8, ls=":")
b.set(title="prediction error on new samples", xlabel="number of components", xticks=k, ylim=(0, None))
b.legend()
for ax in (a, c):
    ax.axvspan(0.34, 0.52, color="C3", alpha=0.15)     # where sugar absorbs
c.set(title=f"coefficients with k = {K} components", xlabel="wavelength", ylabel="coefficient")
c.legend()

print(" k    PCR    PLS")
for i in range(K_MAX):
    print(f"{i + 1:2d}  {errors['PCR'][i]:.3f}  {errors['PLS'][i]:.3f}")
print(f"best possible {best_possible:.3f}")
plt.show()
