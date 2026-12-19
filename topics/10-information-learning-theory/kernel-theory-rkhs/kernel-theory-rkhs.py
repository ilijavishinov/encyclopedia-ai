"""Kernels & RKHS: function spaces where every wiggle has a price.

Finds the curve with the smallest norm through a few points, adds a detour that
the data cannot see, and shows what each one costs in the kernel's own currency.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
KERNEL = "Gaussian"   # Gaussian, Matérn 3/2, exponential, min(x, x')
LENGTH = 0.15         # length scale (not used by min)
DETOUR = 1.5          # size t of the detour: its norm
RIDGE = 1e-8          # penalty λ; close to 0 = pass through every point
PEAK = 33             # grid position (0 to 60) where the detour is largest
POINTS = {6: 0.5, 15: 1.1, 27: -0.6, 40: 0.2, 51: 1.0}  # grid position: y

KERNELS = {
    "Gaussian": lambda a, b: np.exp(-(a - b)**2 / (2 * LENGTH**2)),
    "Matérn 3/2": lambda a, b: (1 + np.sqrt(3) * abs(a - b) / LENGTH) * np.exp(-np.sqrt(3) * abs(a - b) / LENGTH),
    "exponential": lambda a, b: np.exp(-abs(a - b) / LENGTH),
    "min(x, x')": np.minimum,
}
x = np.linspace(0, 1, 61)                      # everything lives on this grid, so the norms are exact
data, y = np.array(list(POINTS)), np.array(list(POINTS.values()))


def gram(name):
    return KERNELS[name](x[:, None], x[None, :])


def spectrum(K):
    """Mercer: kernel = sum of λ_j e_j(x) e_j(x'), largest λ first."""
    values, vectors = np.linalg.eigh(K / len(x))
    return np.maximum(values[::-1], 1e-17), vectors[:, ::-1] * np.sqrt(len(x))


# --- compute ------------------------------------------------------------
K = gram(KERNEL)
K_data = K[np.ix_(data, data)]
eye = np.eye(len(data))
alpha = np.linalg.solve(K_data + RIDGE * eye, y)               # weight of the bump on each point
fit = K[:, data] @ alpha
norm2 = alpha @ K_data @ alpha

# The detour: the bump at PEAK minus the part that the bumps on the data can imitate. It is 0 at all data points.
beta = np.linalg.solve(K_data + 1e-9 * eye, K[data, PEAK])
reach = np.sqrt(K[PEAK, PEAK] - K[data, PEAK] @ beta)
weights_fit, weights_detour = np.zeros((2, len(x)))
weights_fit[data] = alpha
weights_detour[PEAK] = 1 / reach
weights_detour[data] -= beta / reach                           # now it has norm 1
other = fit + DETOUR * K @ weights_detour

# how far any function with this fit and this norm can be from the fit (the "power function")
solved = np.linalg.solve(K_data + 1e-9 * eye, K[data])
power = np.sqrt(np.maximum(np.diag(K) - (K[data] * solved).sum(0), 0))

values, waves = spectrum(K)
cost = lambda w: values * (waves.T @ w)**2                     # squared norm spent on each wave
cost_fit, cost_other = cost(weights_fit), cost(weights_fit + DETOUR * weights_detour)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["fit", "fit"], ["prices", "cost"]], figsize=(9, 7.5), height_ratios=[1.6, 1],
                             layout="constrained")
band = abs(DETOUR) * power
ax["fit"].fill_between(x, fit - band, fit + band, color="C1", alpha=0.18, label="all with this fit and this norm or less")
ax["fit"].plot(x, K[:, data] * alpha, color="0.6", lw=0.9)
ax["fit"].plot([], [], color="0.6", lw=0.9, label="bumps $α_i k(x_i, ·)$")
ax["fit"].plot(x, other, "C1", lw=2, label="same fit plus a detour")
ax["fit"].plot(x, fit, "C0", lw=2.5, label="cheapest fit")
ax["fit"].axvline(x[PEAK], color="C1", ls="--", lw=1)
ax["fit"].plot(x[data], y, "ko", ms=7)
ax["fit"].set(title=f"{KERNEL} kernel", xlabel="x", ylabel="f(x)", xlim=(0, 1), ylim=(-2.6, 2.8))
ax["fit"].legend(ncols=2, loc="upper right")
j = np.arange(1, 21)
for name, color in zip(KERNELS, ["C0", "C2", "C3", "C6"]):
    ax["prices"].semilogy(j, spectrum(gram(name))[0][:20], color=color, lw=3 if name == KERNEL else 1.4, label=name)
ax["prices"].set(title="price list: slow waves are cheap", xlabel="wave j", ylabel="eigenvalue λ", ylim=(1e-10, 1))
ax["prices"].legend(loc="lower left")
ax["cost"].bar(j - 0.2, cost_fit[:20], 0.4, color="C0", label="cheapest fit")
ax["cost"].bar(j + 0.2, cost_other[:20], 0.4, color="C1", label="with detour")
ax["cost"].set(title="where the squared norm is spent", xlabel="wave j", ylabel="cost")
ax["cost"].legend()

print(f"squared norm, cheapest fit     {norm2:.2f}   (sum over the waves: {cost_fit.sum():.2f})")
print(f"squared norm of the detour     {DETOUR**2:.2f}")
print(f"squared norm, fit + detour     {cost_other.sum():.2f}   (Pythagoras: the two simply add)")
print(f"integral of f'(x)²             {np.sum(np.diff(fit)**2) * 60:.2f}   (equals the norm for the min kernel)")
print(f"reach P(x) at the dashed line  {reach:.3f}")
print(f"RMS error at the data          {np.sqrt(np.mean((fit[data] - y)**2)):.3f}")
plt.show()
