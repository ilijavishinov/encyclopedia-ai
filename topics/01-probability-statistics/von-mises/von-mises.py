"""von Mises distribution & circular statistics.

Draws angles with the Best-Fisher sampler, averages them as arrows instead of numbers, and fits the
concentration by matching the length of the average arrow.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import i0e, i1e       # Bessel functions times exp(-kappa): no overflow

# --- knobs (same as on the page) ---------------------------------------
DATA = "single"         # single (one von Mises peak) or axial (two opposite peaks: orientations)
MU = 350                # true mean direction in degrees
KAPPA = 4.0             # concentration: 0 = uniform (0 to 20)
N = 60                  # number of angles (5 to 400)
WRAPPED_NORMAL = False  # overlay a wrapped normal with the same resultant length
SEED = 1


def sample_von_mises(mu, kappa, rng):
    """Best & Fisher (1979): propose from a wrapped Cauchy, keep with the right probability."""
    if kappa < 1e-6:
        return rng.uniform(0, 2 * np.pi)
    a = 1 + np.sqrt(1 + 4 * kappa**2)
    b = (a - np.sqrt(2 * a)) / (2 * kappa)
    r = (1 + b**2) / (2 * b)
    while True:
        z, u, side = np.cos(np.pi * rng.uniform()), rng.uniform(), rng.uniform()
        f = (1 + r * z) / (r + z)                        # cosine of the proposed angle
        c = kappa * (r - f)
        if c * (2 - c) > u or np.log(c / u) + 1 - c >= 0:
            return mu + np.sign(side - 0.5) * np.arccos(np.clip(f, -1, 1))


def von_mises_pdf(t, mu, kappa):
    return np.exp(kappa * (np.cos(t - mu) - 1)) / (2 * np.pi * i0e(kappa))


def wrapped_normal_pdf(t, mu, length):
    """Normal density wound around the circle, as its Fourier series; `length` is E[cos(t - mu)]."""
    p = np.arange(1, 80)
    return (1 + 2 * np.cos(np.outer(t - mu, p)) @ (length ** (p**2.0))) / (2 * np.pi)


def resultant_length(kappa):
    """A(kappa) = I1 / I0 = the expected length of the average arrow."""
    return i1e(kappa) / i0e(kappa)


def fit_kappa(length):
    """Maximum likelihood: the kappa whose expected length equals the observed one (bisection)."""
    low, high = 0.0, 5000.0
    for _ in range(80):
        middle = (low + high) / 2
        low, high = (middle, high) if resultant_length(middle) < length else (low, middle)
    return middle


def mean_arrow(angles):
    """Average position on the unit circle: direction and length."""
    c, s = np.cos(angles).mean(), np.sin(angles).mean()
    return np.arctan2(s, c) % (2 * np.pi), np.hypot(c, s)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
peaks = np.radians(MU) + (np.array([0, np.pi]) if DATA == "axial" else np.array([0]))
theta = np.array([sample_von_mises(peaks[i % len(peaks)], KAPPA, rng) for i in range(N)]) % (2 * np.pi)
direction, length = mean_arrow(theta)
naive = theta.mean()                                     # the wrong way: averages 359 and 1 to 180
axis, doubled = mean_arrow(2 * theta)                    # for lines without head and tail: double, then halve
total = N * length
rayleigh_p = min(1, np.exp(np.sqrt(1 + 4 * N + 4 * (N**2 - total**2)) - (1 + 2 * N)))     # Zar's correction

t = np.linspace(0, 2 * np.pi, 361)
curves = [("true density", np.mean([von_mises_pdf(t, m, KAPPA) for m in peaks], axis=0), "C0", "-")]
if WRAPPED_NORMAL:
    wrapped = np.mean([wrapped_normal_pdf(t, m, resultant_length(KAPPA)) for m in peaks], axis=0)
    curves.append(("wrapped normal", wrapped, "C4", "--"))

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
left.plot(np.cos(t), np.sin(t), color="0.6", lw=1)
scale = 0.6 / max(curves[0][1].max(), 0.4)
for name, pdf, color, style in curves:
    left.plot((1 + scale * pdf) * np.cos(t), (1 + scale * pdf) * np.sin(t), style, color=color, label=name)
    right.plot(np.degrees(t), np.radians(pdf), style, color=color, label=name)
bins = np.minimum(theta // np.radians(5), 71)            # stack the dots in 5-degree bins, towards the centre
level = np.array([np.sum(bins[:i] == b) for i, b in enumerate(bins)])
radius, spot = 0.94 - 0.05 * np.minimum(level, 17), np.radians(5 * bins + 2.5)
left.plot(radius * np.cos(spot), radius * np.sin(spot), ".", color="C2", ms=6, label="data (stacked)")
left.plot([0, 1.12 * np.cos(naive)], [0, 1.12 * np.sin(naive)], "--", color="C7", label="naive mean")
left.annotate("", (length * np.cos(direction), length * np.sin(direction)), (0, 0),
              arrowprops={"arrowstyle": "-|>", "color": "C1", "lw": 3, "shrinkA": 0, "shrinkB": 0})
left.plot([], [], color="C1", lw=3, label="average arrow (length R)")
for degrees in (0, 90, 180, 270):
    angle = np.radians(degrees)
    left.text(1.75 * np.cos(angle), 1.75 * np.sin(angle), f"{degrees}°", ha="center", va="center")
left.set(title=f"average arrow: length R = {length:.2f}, direction {np.degrees(direction):.0f}°",
         xlim=(-1.9, 1.9), ylim=(-1.9, 1.9), aspect="equal")
left.axis("off")
left.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncols=2)

right.hist(np.degrees(theta), 36, (0, 360), density=True, color="C2", alpha=0.45, label="data")
right.axvline(np.degrees(direction), color="C1", lw=2.2, label="circular mean")
right.axvline(np.degrees(naive), color="C7", ls="--", label="naive mean")
right.set(title="the same data, cut open at 0°", xlabel="angle (degrees)", ylabel="density per degree",
          xlim=(0, 360), xticks=range(0, 361, 90))
right.margins(y=0.2)
right.legend(loc="upper center", ncols=2, frameon=True, framealpha=1)

print(f"circular mean          {np.degrees(direction):.1f}°   (true {MU}°)")
print(f"naive mean of angles   {np.degrees(naive):.1f}°")
expected = 0 if DATA == "axial" else resultant_length(KAPPA)     # opposite peaks cancel
print(f"resultant length R     {length:.3f}   (theory {expected:.3f})")
print(f"circular sd            {np.degrees(np.sqrt(-2 * np.log(length))):.1f}°")
print(f"fitted kappa           {fit_kappa(length):.2f}   (true {KAPPA})")
print(f"Rayleigh test p        {rayleigh_p:.2g}")
print(f"doubled angles         R = {doubled:.3f}, axis at {np.degrees(axis / 2):.0f}°")
plt.show()
