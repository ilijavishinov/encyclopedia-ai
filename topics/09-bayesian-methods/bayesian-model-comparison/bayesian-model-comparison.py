"""Bayesian model comparison: evidence, WAIC & LOO.

Fits polynomials of degree 0 to 8 with exact Bayesian linear regression and
scores them by the evidence, by leave-one-out prediction and by WAIC.
"""
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial import legendre

# --- knobs (same as on the page) ---------------------------------------
TRUTH = "cubic"     # line, cubic, sine
DEGREE = 3          # the degree drawn in the first panel
N = 25              # data points
NOISE = 0.5         # noise standard deviation (known to the models)
PRIOR_WIDTH = 1.0   # prior sd of every coefficient
SEED = 7
DEGREES = np.arange(9)

CURVES = {
    "line": lambda x: 1.5 * x,
    "cubic": lambda x: 3.2 * x**3 - 1.8 * x + 0.5,
    "sine": lambda x: 1.2 * np.sin(4 * x),
}
curve = CURVES[TRUTH]
grid = np.linspace(-1, 1, 81)


def log_normal(y, mean, var):
    return -0.5 * (np.log(2 * np.pi * var) + (y - mean) ** 2 / var)


def fit(x, y, degree, width):
    """Exact posterior N(w, C) of the coefficients and every score in closed form."""
    F = legendre.legvander(x, degree)                       # orthogonal polynomials as features
    A = F.T @ F / NOISE**2 + np.eye(degree + 1) / width**2
    C = np.linalg.inv(A)
    w = C @ F.T @ y / NOISE**2
    mean, var = F @ w, np.einsum("ij,jk,ik->i", F, C, F)    # the curve at the data points
    scores = {}
    # evidence: y is Gaussian once the coefficients are averaged over the prior
    scores["evidence"] = (log_normal(y, mean, NOISE**2).sum() - 0.5 * w @ w / width**2
                          - (degree + 1) * np.log(width) - 0.5 * np.linalg.slogdet(A)[1])
    # leave-one-out without refitting: undo the pull of point i on its own prediction
    leverage = var / NOISE**2
    scores["LOO"] = log_normal(y, y - (y - mean) / (1 - leverage), NOISE**2 / (1 - leverage)).sum()
    # WAIC: score the seen data, subtract how much each score varies across the posterior
    wobble = (2 * var**2 + 4 * var * (y - mean) ** 2) / (4 * NOISE**4)
    scores["WAIC"] = (log_normal(y, mean, NOISE**2 + var) - wobble).sum()
    # oracle (only possible in a simulation): expected score of new data from the true curve
    G = legendre.legvander(grid, degree)
    g_mean, g_var = G @ w, np.einsum("ij,jk,ik->i", G, C, G)
    new = log_normal(curve(grid), g_mean, NOISE**2 + g_var) - 0.5 * NOISE**2 / (NOISE**2 + g_var)
    scores["new data"] = len(x) * new.mean()
    return scores, wobble.sum(), g_mean, np.sqrt(g_var)


def make_data(rng):
    x = np.sort(rng.uniform(-1, 1, N))
    return x, curve(x) + rng.normal(0, NOISE, N)


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
x, y = make_data(rng)
fits = [fit(x, y, d, PRIOR_WIDTH) for d in DEGREES]
names = ["evidence", "LOO", "WAIC", "new data"]
table = {k: np.array([f[0][k] for f in fits]) for k in names}
probability = np.exp(table["evidence"] - table["evidence"].max())
probability /= probability.sum()

widths = np.geomspace(0.1, 100, 41)
sweep = {k: np.array([fit(x, y, DEGREE, t)[0][k] for t in widths]) for k in ["evidence", "LOO"]}

picks = {k: np.zeros(len(DEGREES)) for k in ["evidence", "LOO", "new data"]}
for _ in range(200):
    data = make_data(rng)
    repeated = [fit(*data, d, PRIOR_WIDTH)[0] for d in DEGREES]
    for k in picks:
        picks[k][np.argmax([r[k] for r in repeated])] += 1 / 200

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(9.5, 7.5), layout="constrained")
_, effective, mean, sd = fits[DEGREE]
ax[0, 0].fill_between(grid, mean - 2 * np.hypot(sd, NOISE), mean + 2 * np.hypot(sd, NOISE), alpha=0.1)
ax[0, 0].fill_between(grid, mean - 2 * sd, mean + 2 * sd, color="C0", alpha=0.25)
ax[0, 0].plot(grid, mean, "C0", label=f"degree {DEGREE}")
ax[0, 0].plot(grid, curve(grid), "k--", lw=1.2, label="true curve")
ax[0, 0].plot(x, y, "o", color="C1", ms=5, label="data")
ax[0, 0].set(title="fit with ±2 sd bands", xlabel="x", ylabel="y")
ax[0, 0].legend()

styles = {"evidence": "C0o-", "LOO": "C1o-", "WAIC": "C2o-", "new data": "k.--"}
for k in names:
    ax[0, 1].plot(DEGREES, table[k] - table[k].max(), styles[k], ms=4, label=f"{k}: best {table[k].argmax()}")
ax[0, 1].set(title="score of every degree", xlabel="polynomial degree", ylabel="nats below the best", ylim=(-16, 1))
ax[0, 1].legend()

for k in sweep:
    ax[1, 0].semilogx(widths, sweep[k] - sweep[k].max(), styles[k][:2], lw=2, label=k)
ax[1, 0].axvline(PRIOR_WIDTH, color="0.5", ls=":")
ax[1, 0].set(title=f"effect of the prior width, degree {DEGREE}", xlabel="prior sd of the coefficients",
             ylabel="nats below own best")
ax[1, 0].legend()

for i, (k, color) in enumerate(zip(picks, ["C0", "C1", "0.5"])):
    ax[1, 1].bar(DEGREES + 0.27 * (i - 1), picks[k], 0.27, color=color, label=k)
ax[1, 1].set(title="which degree wins on 200 datasets", xlabel="chosen degree", ylabel="share of datasets", xticks=DEGREES)
ax[1, 1].legend()

print("degree     " + "".join(f"{d:>8}" for d in DEGREES))
for k in names:
    print(f"{k:<11}" + "".join(f"{v:>8.1f}" for v in table[k]))
print(f"{'P(degree)':<11}" + "".join(f"{v:>8.1%}" for v in probability))
print(f"effective parameters of degree {DEGREE}: {effective:.1f} of {DEGREE + 1}")
plt.show()
