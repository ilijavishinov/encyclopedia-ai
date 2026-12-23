"""Cox proportional hazards: partial likelihood, Newton-Raphson, Breslow baseline, Schoenfeld check.

Simulates a randomised trial (treatment, age, biomarker), fits the Cox model by Newton-Raphson
on the log partial likelihood (Efron or Breslow ties, optional ridge penalty), predicts one
patient's survival from the Breslow baseline and tests proportional hazards.

The same fit in scikit-survival (X = covariate matrix, y = Surv.from_arrays(event, time)):
    from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
    CoxPHSurvivalAnalysis(alpha=N * RIDGE_ALPHA, ties=TIES).fit(X, y).coef_
    CoxnetSurvivalAnalysis(l1_ratio=1.0, alphas=[0.02]).fit(X, y)   # lasso; always Breslow ties
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
N = 400                # patients, 50 .. 1500
HR_TREAT = 0.6         # true hazard ratio of treatment, 0.25 .. 2
HR_AGE = 1.5           # per 10 years of age, 0.5 .. 3
HR_BIOMARKER = 1.4     # per SD of biomarker, 0.5 .. 3
WEAR_OFF_YEAR = None   # the treatment effect fades linearly to nothing by this year (None = never)
DROPOUT = 0.05         # dropout rate per year (censoring), 0 .. 0.6
ROUND_TO = 0           # round times up to this many years (0 = exact, 1/12 = months, 1 = years: ties)
NOISE_MARKERS = 0      # extra covariates with no effect, 0 .. 10
TIES = "efron"         # "efron" or "breslow"
RIDGE_ALPHA = 0.0      # ridge penalty per patient (scikit-survival's alpha = N * RIDGE_ALPHA)
PATIENT = (70, 1.0)    # age and biomarker of the patient whose survival curve is drawn
SEED = 4
SHAPE, SCALE, END = 1.5, 5.0, 8.0   # Weibull baseline (age 60, untreated, biomarker 0); study ends at year 8

rng = np.random.default_rng(SEED)
beta_true = np.r_[np.log([HR_TREAT, HR_AGE, HR_BIOMARKER]), np.zeros(NOISE_MARKERS)]
H0_true = lambda t: (t / SCALE) ** SHAPE
beta_treat = lambda t: np.log(HR_TREAT) * (np.ones_like(t) if WEAR_OFF_YEAR is None else np.clip(1 - t / WEAR_OFF_YEAR, 0, 1))
grid = np.linspace(0, END, 801)                     # cumulative hazard of a treated reference patient
mid = (grid[1:] + grid[:-1]) / 2
H_treated = np.r_[0, np.cumsum(np.diff(H0_true(grid)) * np.exp(beta_treat(mid)))]

# --- simulate the trial -------------------------------------------------
treated = rng.random(N) < 0.5
age = np.clip(rng.normal(60, 10, N), 30, 90)
X = np.column_stack([treated, (age - 60) / 10, rng.normal(size=N), rng.normal(size=(N, NOISE_MARKERS))])
y = rng.exponential(size=N) / np.exp(X[:, 1:] @ beta_true[1:])         # needed cumulative hazard
T = np.where(treated, np.interp(y, H_treated, grid, right=np.inf), SCALE * y ** (1 / SHAPE))
T[treated & (y >= H_treated[-1])] = np.inf
C = rng.exponential(1 / DROPOUT, N) if DROPOUT > 0 else np.full(N, np.inf)
time, event = np.minimum.reduce([T, C, np.full(N, END)]), T <= np.minimum(C, END)
if ROUND_TO:
    time = np.minimum(END, ROUND_TO * np.ceil(time / ROUND_TO - 1e-9))


def cox_terms(beta):
    """Log partial likelihood, score, information and Schoenfeld residuals (Efron or Breslow ties)."""
    w = np.exp(X @ beta)
    ll, U, I, resid = 0.0, np.zeros(len(beta)), np.zeros((len(beta), len(beta))), []
    for t in np.unique(time[event]):
        R, D = time >= t, (time == t) & event
        s0, s1, s2 = w[R].sum(), w[R] @ X[R], (X[R] * w[R, None]).T @ X[R]
        a0, a1, a2 = w[D].sum(), w[D] @ X[D], (X[D] * w[D, None]).T @ X[D]
        d, xbar = D.sum(), 0
        ll += np.log(w[D]).sum()
        U += X[D].sum(axis=0)
        for r in range(d):                           # Efron: remove the tied failures r/d at a time
            f = r / d if TIES == "efron" else 0.0
            m = (s1 - f * a1) / (s0 - f * a0)
            ll -= np.log(s0 - f * a0)
            U -= m
            I += (s2 - f * a2) / (s0 - f * a0) - np.outer(m, m)
            xbar = xbar + m / d
        resid += [(t, x - xbar) for x in X[D]]
    return ll, U, I, resid


t_ev = np.unique(time[event])
in_risk = time[None, :] >= t_ev[:, None]               # risk set of every distinct event time
fails = (time[None, :] == t_ev[:, None]) & event
d_ev = fails.sum(axis=1)


def loglik(beta):
    """Only the log partial likelihood, all event times at once (for the contour map)."""
    w = np.exp(X @ beta)
    s0, a0, ll = in_risk @ w, fails @ w, np.log(w[event]).sum()
    for r in range(d_ev.max()):
        f = r / d_ev if TIES == "efron" else 0.0
        ll -= np.log(s0 - f * a0)[d_ev > r].sum()
    return ll


def fit(beta, ridge=N * RIDGE_ALPHA):
    """Newton-Raphson on log PL - ridge/2 |beta|^2, halving steps that go downhill."""
    path = [beta]
    obj = lambda b: cox_terms(b)[0] - ridge / 2 * b @ b
    for _ in range(50):
        ll, U, I, _ = cox_terms(beta)
        step = np.linalg.solve(I + ridge * np.eye(len(beta)), U - ridge * beta)
        h = 1.0
        while obj(beta + h * step) < obj(beta) - 1e-9 and h > 1e-6:
            h /= 2
        beta = beta + h * step
        path.append(beta)
        if np.abs(h * step).max() < 1e-9:
            break
    return beta, np.array(path)


beta, path = fit(np.zeros(X.shape[1]))
ll, U, I, resid = cox_terms(beta)
V = np.linalg.inv(I)
se = np.sqrt(np.diag(V))

# Breslow baseline cumulative hazard, and the reader's patient
H0 = np.cumsum([((time == t) & event).sum() / np.exp(X[time >= t] @ beta).sum() for t in t_ev])
x_pat = lambda arm: np.r_[arm, (PATIENT[0] - 60) / 10, PATIENT[1], np.zeros(NOISE_MARKERS)]

# scaled Schoenfeld residuals and the Grambsch-Therneau test on the Kaplan-Meier time scale
D = len(resid)
rt = np.array([t for t, _ in resid])
scaled = beta + D * np.array([r for _, r in resid]) @ V
at_risk = np.array([(time >= t).sum() for t in t_ev])
km = np.cumprod(1 - np.array([((time == t) & event).sum() for t in t_ev]) / at_risk)
g = 1 - np.r_[1, km][np.searchsorted(t_ev, rt)]           # 1 - KM just before each event
gc = g - g.mean()
p_ph = 2 * norm.sf(np.sqrt((gc @ (scaled - beta)) ** 2 / (D * np.diag(V) * (gc @ gc))))


def smooth(x, v, at, span=0.5):
    """Local straight-line fit with tricube weights (LOESS)."""
    out = []
    for x0 in at:
        d = np.abs(x - x0)
        h = max(0.3, np.sort(d)[int(span * len(x)) - 1]) * 1.0001
        wt = np.clip(1 - (d / h) ** 3, 0, None) ** 3
        out.append(np.polyval(np.polyfit(x, v, 1, w=np.sqrt(wt)), x0))
    return np.array(out)


# --- draw ----------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
ax = axes[0]
b0, b2 = np.meshgrid(np.linspace(beta[0] - 0.9, max(0.15, beta[0] + 0.6), 40),
                     np.linspace(min(-0.1, beta[2] - 0.5), beta[2] + 0.5, 32))
Z = np.vectorize(lambda u, v: loglik(np.r_[u, beta[1], v, beta[3:]]))(b0, b2)
ax.contour(b0, b2, Z, levels=ll - np.array([50, 32, 18, 8, 2, 0.5]), colors="0.5", linewidths=1, linestyles="solid")
ax.plot(path[:, 0], path[:, 2], "o-", color="C7", label="Newton steps from 0")
ax.plot(beta_true[0], beta_true[2], "kx", ms=9, mew=2, label="true β")
ax.set(title="log partial likelihood (other coefficients fixed)", xlabel="β treatment", ylabel="β biomarker")
ax.legend(loc="upper right")

ax = axes[1]
tg = np.linspace(0, END, 300)
lin_true = np.log(HR_AGE) * (PATIENT[0] - 60) / 10 + np.log(HR_BIOMARKER) * PATIENT[1]
for arm, color, name in [(0, "C1", "untreated"), (1, "C0", "treated")]:
    S = np.exp(-H0 * np.exp(x_pat(arm) @ beta))
    ax.step(np.r_[0, t_ev, END], np.r_[1, S, S[-1]], where="post", color=color, lw=2.2, label=f"Cox prediction, {name}")
    ax.plot(tg, np.exp(-np.exp(lin_true) * (np.interp(tg, grid, H_treated) if arm else H0_true(tg))), "--", color=color, lw=1.3)
ax.plot([], [], "--", color="0.4", label="true curves")
ax.set(title=f"patient aged {PATIENT[0]}, biomarker {PATIENT[1]:+g} SD", xlabel="years", ylabel="survival S(t)", ylim=(0, 1.02))
ax.legend()

ax = axes[2]
ax.plot(rt, scaled[:, 0], ".", color="0.6", ms=3, alpha=0.5, label="scaled Schoenfeld residuals")
ts = np.linspace(rt.min(), rt.max(), 48)
ax.plot(ts, smooth(rt, scaled[:, 0], ts), color="C0", lw=2.5, label="smoother")
ax.axhline(beta[0], color="C7", ls=":", label="Cox estimate (constant)")
ax.plot(tg, beta_treat(tg), "k--", lw=1.3, label="true β(t)")
half = 1.08 * np.quantile(np.abs(scaled[:, 0] - beta[0]), 0.995)
ax.set(title=f"treatment: test of a constant effect p = {p_ph[0]:.3g}", xlabel="time of the event (years)",
       ylabel="scaled residual ≈ β(t)", ylim=(beta[0] - half, beta[0] + 1.6 * half))
ax.legend(loc="upper center", ncol=2)

names = ["treatment", "age per 10 y", "biomarker per SD"]
print(f"events / patients   {event.sum()} / {N}   ({len(t_ev)} distinct event times, ties: {TIES})")
print(f"Newton steps        {len(path) - 1}   log partial likelihood {ll:.2f}")
for j, name in enumerate(names):
    ci = np.exp(beta[j] + np.array([-1.96, 1.96]) * se[j])
    print(f"HR {name:<16} {np.exp(beta[j]):.2f} ({ci[0]:.2f}-{ci[1]:.2f})  true {np.exp(beta_true[j]):.2f}",
          f"  PH test p = {p_ph[j]:.3g}")
H5 = np.r_[0, H0][np.searchsorted(t_ev, 5, side="right")]
for arm, name in [(0, "untreated"), (1, "treated")]:
    print(f"5-year survival, {name:<9} {np.exp(-H5 * np.exp(x_pat(arm) @ beta)):.0%}")
plt.show()
