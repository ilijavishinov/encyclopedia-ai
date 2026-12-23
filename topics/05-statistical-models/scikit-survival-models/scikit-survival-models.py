"""scikit-survival: every model side by side.

Fits every estimator of scikit-survival 0.28 on the lab's simulated patients (the same random
numbers, so the same patients as on the page), prints a leaderboard on the test patients and
draws one patient's predicted survival curves next to a bar chart of the C-index.

This page is the one exception to the NumPy-only rule. It needs:  pip install scikit-survival
"""
import math
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sksurv.compare import compare_survival
from sksurv.ensemble import (ComponentwiseGradientBoostingSurvivalAnalysis, ExtraSurvivalTrees,
                             GradientBoostingSurvivalAnalysis, RandomSurvivalForest)
from sksurv.kernels import ClinicalKernelTransform
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis, IPCRidge
from sksurv.meta import EnsembleSelection, EnsembleSelectionRegressor, Stacking
from sksurv.metrics import (concordance_index_censored, concordance_index_ipcw, cumulative_dynamic_auc,
                            integrated_brier_score)
from sksurv.nonparametric import (CensoringDistributionEstimator, SurvivalFunctionEstimator,
                                  cumulative_incidence_competing_risks, ipc_weights, nelson_aalen_estimator)
from sksurv.svm import (FastKernelSurvivalSVM, FastSurvivalSVM, HingeLossSurvivalSVM, MinlipSurvivalAnalysis,
                        NaiveSurvivalSVM)
from sksurv.tree import ExtraSurvivalTree, SurvivalTree
from sksurv.util import Surv

warnings.filterwarnings("ignore", category=ConvergenceWarning)   # the SVMs stop at max_iter, as on the page

# --- knobs (same as on the page) ---------------------------------------
SEED = 1
N_TRAIN = 300            # training patients (400 test patients)
CENSORING = 0.15         # drop-out rate per year (follow-up also ends after 5 years)
NONLINEARITY = 1.0       # 0 = the true log-hazard is linear (Cox is exactly right), 1 = bent
AUC_YEARS = 2.0          # time for the time-dependent AUC
PATIENT = 207            # test patient whose curves are drawn (the lab's default for seed 1)

SHAPE, SCALE, END = 1.3, 0.21, 5.0     # Weibull baseline: hazard 0.21 * 1.3 t^0.3 per year
TAU = 4 * 365                          # IPCW C-index counts events before 4 years
GRID = 365 * np.arange(1, 17) / 4      # Brier score every quarter year from 0.25 to 4 years


class LabRNG:
    """The page's random numbers (mulberry32 + polar Box-Muller), so both draw the same patients."""
    def __init__(self, seed):
        self.s, self.spare = (seed & 0xFFFFFFFF) or 1, None

    def u(self):
        self.s = (self.s + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.s
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    def n(self):
        if self.spare is not None:
            v, self.spare = self.spare, None
            return v
        while True:
            u, v = 2 * self.u() - 1, 2 * self.u() - 1
            q = u * u + v * v
            if 0 < q < 1:
                break
        f = math.sqrt(-2 * math.log(q) / q)
        self.spare = v * f
        return u * f


def log_hazard(X):
    age, a, b, treated, grade, _ = X.T
    linear = 0.6 * age + 0.5 * a - 0.6 * treated + 0.4 * (grade - 2)
    bent = 0.9 * (b**2 - 1) + 0.5 * treated * np.sign(a) + 0.8 * (age > 0.8)   # U-shape, interaction, threshold
    return linear + NONLINEARITY * bent


def patients(seed, n):
    """Features: age, marker A, marker B (standard normal), treated (0/1), grade (1-3), noise.
    Event time: Weibull proportional hazards. Censoring: drop-out (half of them deaths from other causes)."""
    R = LabRNG(seed)
    rows = np.array([[R.n(), R.n(), R.n(), float(R.u() < 0.5), 1.0 + math.floor(3 * R.u()), R.n(),
                      R.u(), R.u(), R.u()] for _ in range(n)])
    X, (u1, u2, u3) = rows[:, :6], rows[:, 6:].T
    T = (-np.log(u1) / (SCALE * np.exp(log_hazard(X)))) ** (1 / SHAPE)
    C = -np.log(u2) / CENSORING if CENSORING > 0 else np.full(n, np.inf)
    event = T <= np.minimum(C, END)
    days = np.where(event, np.ceil(365 * T), np.where(C < END, np.ceil(365 * C), 1826.0))
    cause = np.where(event, 1, np.where((C < END) & (u3 < 0.5), 2, 0))
    return X, days, event, cause


Xtr, ttr, etr, ctr = patients(SEED, N_TRAIN)
Xte, tte, ete, cte = patients(SEED + 500, 400)
ytr, yte = Surv.from_arrays(etr, ttr), Surv.from_arrays(ete, tte)
mu, sd = Xtr.mean(0), Xtr.std(0)
Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd          # every model sees standardized features
print(f"{N_TRAIN} training patients: {etr.sum()} events, {(ctr == 2).sum()} deaths from other causes, "
      f"{(~etr).mean():.0%} censored")

# nonparametric: no covariates
km = SurvivalFunctionEstimator().fit(ytr)
na_t, na_h = nelson_aalen_estimator(etr, ttr)
cens = CensoringDistributionEstimator().fit(ytr)
w = ipc_weights(etr, ttr)
print(f"censoring survival G(2 y) = {cens.predict_proba(np.array([730.0]))[0]:.2f}; "
      f"IPC weights of the events: {w[etr].min():.2f} to {w[etr].max():.2f}")
if (ctr == 2).any():   # with no competing event in the data the function fails (one cause only)
    _, cif = cumulative_incidence_competing_risks(ctr, ttr)
    k5 = np.searchsorted(np.unique(ttr), 1825, side="right") - 1
    print(f"5-year cumulative incidence: disease {cif[1, k5]:.2f}, other causes {cif[2, k5]:.2f}; "
          f"1 - Kaplan-Meier (other causes as censored) {1 - km.predict_proba(np.array([1825.0]))[0]:.2f}")


def cindex(est, X, y):
    return concordance_index_censored(y["event"], y["time"], est.predict(X))[0]


def rmse_log_time(est, X, y):    # an error (lower is better) on the events of the held-out fold
    e = y["event"]
    return np.sqrt(np.mean((np.log(est.predict(X[e])) - np.log(y["time"][e])) ** 2))


def boost(**kw):
    return GradientBoostingSurvivalAnalysis(random_state=0, **kw)


def forest(cls, **kw):
    return cls(random_state=0, **kw)


# name: (estimator, predicts "risk" or "time")
cox, rsf, gbm = CoxPHSurvivalAnalysis(), forest(RandomSurvivalForest), boost()
models = {
    "CoxPH": (cox, "risk"),
    "Coxnet": (CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=[0.02], fit_baseline_model=True), "risk"),
    "IPCRidge": (IPCRidge(alpha=1.0), "time"),
    "SurvivalTree": (SurvivalTree(random_state=0), "risk"),
    "ExtraSurvivalTree": (ExtraSurvivalTree(random_state=0), "risk"),
    "RandomSurvivalForest": (rsf, "risk"),
    "ExtraSurvivalTrees": (forest(ExtraSurvivalTrees), "risk"),
    "GradientBoosting": (gbm, "risk"),
    "ComponentwiseGB": (ComponentwiseGradientBoostingSurvivalAnalysis(random_state=0), "risk"),
    "NaiveSurvivalSVM": (NaiveSurvivalSVM(alpha=1.0, random_state=0), "risk"),
    "HingeLossSurvivalSVM": (HingeLossSurvivalSVM(alpha=1.0, pairs="nearest"), "risk"),   # "all" needs pairs^2 memory
    "FastSurvivalSVM": (FastSurvivalSVM(alpha=1.0, random_state=0), "risk"),
    "FastKernelSurvivalSVM": (FastKernelSurvivalSVM(alpha=1.0, kernel="rbf", random_state=0), "risk"),
    "Minlip": (MinlipSurvivalAnalysis(alpha=1.0, pairs="nearest"), "risk"),
    "Stacking": (Stacking(CoxPHSurvivalAnalysis(), [("cox", cox), ("rsf", rsf), ("gb", gbm)], probabilities=False), "risk"),
    "EnsembleSelection": (EnsembleSelection([
        ("Cox", CoxPHSurvivalAnalysis()), ("Coxnet", CoxnetSurvivalAnalysis(l1_ratio=0.9, alphas=[0.05])),
        ("boosting depth 1", boost(max_depth=1)), ("boosting depth 2", boost(max_depth=2)),
        ("boosting depth 3", boost(max_depth=3)), ("componentwise boosting", ComponentwiseGradientBoostingSurvivalAnalysis()),
        ("tree depth 4", SurvivalTree(max_depth=4, random_state=0)),
        ("forest 50", forest(RandomSurvivalForest, n_estimators=50, min_samples_leaf=10)),
        ("extra trees 50", forest(ExtraSurvivalTrees, n_estimators=50, min_samples_leaf=10)),
        ("fast SVM", FastSurvivalSVM(random_state=0))], scorer=cindex, n_estimators=0.2), "risk"),
    "EnsembleSelectionRegressor": (EnsembleSelectionRegressor([
        ("IPCRidge a=1", IPCRidge(1.0)), ("IPCRidge a=10", IPCRidge(10.0)), ("IPCRidge a=100", IPCRidge(100.0)),
        ("SVM regression", FastSurvivalSVM(rank_ratio=0.0, fit_intercept=True, random_state=0)),
        ("SVM rank+regression", FastSurvivalSVM(rank_ratio=0.5, fit_intercept=True, random_state=0)),
        ("boosting squared d3", boost(loss="squared")), ("boosting squared d1", boost(loss="squared", max_depth=1)),
        ("boosting ipcwls", boost(loss="ipcwls")),
        ("componentwise squared", ComponentwiseGradientBoostingSurvivalAnalysis(loss="squared")),
        ("componentwise ipcwls", ComponentwiseGradientBoostingSurvivalAnalysis(loss="ipcwls"))],
        scorer=rmse_log_time, n_estimators=0.2), "time"),
}
for est, _ in models.values():
    est.fit(Ztr, ytr)

# the clinical kernel treats "treated" as nominal and "grade" as ordinal (it needs a data frame)
def frame(X):
    df = pd.DataFrame(X[:, [0, 1, 2, 5]], columns=["age", "a", "b", "noise"])
    df["treated"] = pd.Categorical(X[:, 3].astype(int), categories=[0, 1])
    df["grade"] = pd.Categorical(X[:, 4].astype(int), categories=[1, 2, 3], ordered=True)
    return df


clin = ClinicalKernelTransform().fit(frame(Xtr))
kclin = FastKernelSurvivalSVM(alpha=1.0, kernel="precomputed", random_state=0).fit(clin.transform(frame(Xtr)), ytr)

eta = log_hazard(Xte)
true_S = np.exp(-SCALE * np.exp(eta)[:, None] * (GRID / 365) ** SHAPE)
rows, curves = [("truth (true log-hazard)", eta, true_S)], {}
rows.append(("Kaplan-Meier", np.zeros(len(tte)), np.tile(km.predict_proba(GRID), (len(tte), 1))))
na_S = np.exp(-na_h[np.searchsorted(na_t, GRID, side="right") - 1])
rows.append(("Nelson-Aalen", np.zeros(len(tte)), np.tile(na_S, (len(tte), 1))))
for name, (est, kind) in models.items():
    p = est.predict(Zte)
    S = None
    if hasattr(est, "predict_survival_function"):
        S = np.array([f(GRID) for f in est.predict_survival_function(Zte)])
        curves[name] = est.predict_survival_function(Zte[PATIENT:PATIENT + 1])[0]
    rows.append((name, p if kind == "risk" else -p, S))            # a longer predicted time means a lower risk
rows.append(("FastKernelSVM clinical", kclin.predict(clin.transform(frame(Xte))), None))

print(f"\n{'model (400 test patients)':28s} {'C-index':>7s} {'IPCW C':>7s} {f'AUC {AUC_YEARS:g}y':>7s} {'IBS':>6s}")
table = []
for name, risk, S in rows:
    c = concordance_index_censored(ete, tte, risk)[0]
    cu = concordance_index_ipcw(ytr, yte, risk, tau=TAU)[0]
    auc = cumulative_dynamic_auc(ytr, yte, risk, [365 * AUC_YEARS])[0][0]
    ibs = integrated_brier_score(ytr, yte, S, GRID) if S is not None else np.nan
    table.append((name, c))
    print(f"{name:28s} {c:7.3f} {cu:7.3f} {auc:7.3f} " + (f"{ibs:6.3f}" if S is not None else "     -"))

ens = models["EnsembleSelection"][0]
print("\nEnsembleSelection keeps", [m.name for m in ens.fitted_models_[np.argsort(-ens._add_diversity_score(
    ens.scores_, np.column_stack([m.predict(Zte) for m in ens.fitted_models_])), kind="mergesort")[:ens.n_estimators_]]])
print("EnsembleSelectionRegressor keeps", [m.name for m in models["EnsembleSelectionRegressor"][0].fitted_models_])
print("Stacking meta-Cox weights on (Cox, forest, boosting) risk:", np.round(models["Stacking"][0].final_estimator_.coef_, 3))
high = models["GradientBoosting"][0].predict(Zte) > np.median(models["GradientBoosting"][0].predict(Zte))
chi2, pval = compare_survival(Surv.from_arrays(ete, tte), high)
print(f"log-rank test, boosting's riskier half vs the rest: chi2 = {chi2:.1f}, p = {pval:.1e}")

# pitfall: loss="ipcwls" only uses the IPC weights if you pass them yourself
plain = boost(loss="ipcwls").fit(Ztr, ytr)
weighted = boost(loss="ipcwls").fit(Ztr, ytr, sample_weight=ipc_weights(etr, ttr))
print("boosting ipcwls C-index: default", round(concordance_index_censored(ete, tte, -plain.predict(Zte))[0], 3),
      "| with sample_weight=ipc_weights", round(concordance_index_censored(ete, tte, -weighted.predict(Zte))[0], 3))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1]})
days = np.linspace(0, 1825, 200)
for name, fn in curves.items():
    ax1.step(fn.x / 365, fn.y, where="post", lw=1.3, alpha=0.85, label=name)
ax1.step(km.unique_time_ / 365, km.prob_, where="post", color="#999999", lw=1, ls=":", label="Kaplan-Meier")
ax1.plot(days / 365, np.exp(-SCALE * np.exp(eta[PATIENT]) * (days / 365) ** SHAPE), "k--", lw=2, label="truth")
ax1.set(xlim=(0, 5), ylim=(0, 1.02), xlabel="years", ylabel="survival probability",
        title=f"Test patient {PATIENT}: every model that predicts a curve")
ax1.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
table.sort(key=lambda r: r[1])
ax2.barh([r[0] for r in table], [r[1] for r in table],
         color=["#222222" if r[0].startswith("truth") else "#257de0" for r in table])
ax2.set(xlim=(0.45, 0.85), xlabel="C-index on the 400 test patients", title="Who ranks the patients best?")
ax2.tick_params(axis="y", labelsize=7.5)
fig.tight_layout()
plt.show()
