"""Fisher information and the Cramér-Rao bound.

Shows log-likelihood "hills" for many datasets, checks that the variance of their slope
at the truth is the Fisher information, and compares estimators with the variance floor.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MODEL = "normal"  # normal (mean), poisson (rate), bernoulli (p), cauchy (centre)
KNOB = None       # noise sd, true rate, true p or scale; None = the page's default for the model
N = 25            # sample size
DATASETS = 2000
SEED = 2

if KNOB is None:
    KNOB = {"normal": 1.0, "poisson": 4.0, "bernoulli": 0.5, "cauchy": 1.0}[MODEL]
TRUTH = KNOB if MODEL in ("poisson", "bernoulli") else 0.0


def draw(rng, size):
    if MODEL == "normal":
        return rng.normal(0, KNOB, size)
    if MODEL == "poisson":
        return rng.poisson(KNOB, size)
    return (rng.random(size) < KNOB).astype(int) if MODEL == "bernoulli" else KNOB * rng.standard_cauchy(size)


def log_density(x, t):
    if MODEL == "normal":
        return -0.5 * ((x - t) / KNOB) ** 2
    if MODEL == "poisson":
        return x * np.log(t) - t
    if MODEL == "bernoulli":
        return np.where(x == 1, np.log(t), np.log1p(-t))
    return -np.log1p(((x - t) / KNOB) ** 2)


def score(x, t):
    """Slope of the log-density in the parameter t."""
    if MODEL == "normal":
        return (x - t) / KNOB**2
    if MODEL == "poisson":
        return x / t - 1
    return (x - t) / (t * (1 - t)) if MODEL == "bernoulli" else 2 * (x - t) / (KNOB**2 + (x - t) ** 2)


def information(knob):
    """Expected squared score of one observation, worked out by hand for each model."""
    if MODEL == "normal":
        return 1 / knob**2
    if MODEL == "poisson":
        return 1 / knob
    return 1 / (knob * (1 - knob)) if MODEL == "bernoulli" else 1 / (2 * knob**2)


def cauchy_mle(x):
    """Fisher scoring: step = total score / total information, starting from the median."""
    t = np.median(x, axis=1)
    for _ in range(12):
        t += score(x, t[:, None]).mean(1) / information(KNOB)
    return t


# --- compute ------------------------------------------------------------
x = draw(np.random.default_rng(SEED), (DATASETS, N))
info = information(KNOB)
floor = 1 / (N * info)
total_score = score(x, TRUTH).sum(1)
half = x[:, :N // 2].mean(1)
estimators = {
    "normal": {"sample mean": x.mean(1), "sample median": np.median(x, 1),
               "0.8 × mean (biased)": 0.8 * x.mean(1)},
    "poisson": {"sample mean": x.mean(1), "sample variance": x.var(1, ddof=1),
                "mean of the first half": half},
    "bernoulli": {"sample proportion": x.mean(1), "pseudo-counts 2 + 2 (biased)": (x.sum(1) + 2) / (N + 4),
                  "first half only": half},
    "cauchy": {"maximum likelihood": cauchy_mle(x) if MODEL == "cauchy" else None,
               "sample median": np.median(x, 1),
               "sample mean": x.mean(1)},
}[MODEL]
relative = {name: values.var() / floor for name, values in estimators.items()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["hills", "hills"], ["score", "info"], ["bars", "bars"]], figsize=(9, 9),
                             height_ratios=[1.6, 1, 0.8], layout="constrained")
lo, hi = {"normal": (-1.5, 1.5), "cauchy": (-2, 2), "bernoulli": (0.001, 0.999),
          "poisson": (max(0.01, TRUTH - 4.5 * floor**0.5), TRUTH + 4.5 * floor**0.5)}[MODEL]
t = np.linspace(lo, hi, 400)
for i, sample in enumerate(x[:24]):
    hill = log_density(sample[:, None], t).sum(0)
    ax["hills"].plot(t, hill - hill.max(), color="C0", lw=2.5 if i == 0 else 0.8, alpha=1 if i == 0 else 0.4)
    ax["hills"].plot(t[hill.argmax()], 0, ".", color="C0")
ax["hills"].plot(t, -0.5 * (t - TRUTH) ** 2 / floor, "--", color="C1", lw=2,
                 label="parabola with curvature n·I")
ax["hills"].axvline(TRUTH, color="k", ls=":", label="true value")
ax["hills"].set(ylim=(-6, 0.5), title="log-likelihood of 24 datasets (dots: their peaks)",
                xlabel="candidate value",
                ylabel="log-likelihood − its max")
ax["hills"].legend(loc="lower center")

width = np.sqrt(N * info)
s = np.linspace(-4, 4, 200) * width
ax["score"].hist(total_score, np.linspace(-4, 4, 26) * width, density=True, color="C0")
ax["score"].plot(s, np.exp(-0.5 * (s / width) ** 2) / (width * np.sqrt(2 * np.pi)), color="C1", lw=2)
ax["score"].set(title="total slope at the truth; curve: variance n·I", xlabel="score", yticks=[])
name, a, b = {"normal": ("noise sd", 0.5, 3), "poisson": ("true rate", 0.5, 10),
              "bernoulli": ("true p", 0.05, 0.95),
              "cauchy": ("scale", 0.5, 3)}[MODEL]
knobs = np.linspace(a, b, 200)
ax["info"].plot(knobs, [information(k) for k in knobs], color="C2")
ax["info"].plot(KNOB, info, "o", color="C2")
ax["info"].set(title="information per observation", xlabel=name, ylim=(0, None))

for row, (name, value) in enumerate(relative.items()):
    ax["bars"].barh(-row, min(value, 3), 0.6, color="C6" if "biased" in name else "C0")
    ax["bars"].text(min(value, 3) + 0.03, -row, f"{value:.2f}" if value < 1000 else "unbounded", va="center")
ax["bars"].axvline(1, color="C1", ls="--", lw=2)
ax["bars"].set(yticks=[0, -1, -2], yticklabels=relative, xlim=(0, 3.4), title="variance ÷ Cramér-Rao floor")
ax["bars"].grid(axis="y", visible=False)

print(f"information per observation  {info:.3f}")
print(f"variance of the total score  {total_score.var():.2f}   (n·I = {N * info:.2f})")
print(f"floor on the standard error  {floor**0.5:.3f}")
for name, value in relative.items():
    print(f"{name:<34}{value:.2f} × the floor")
plt.show()
