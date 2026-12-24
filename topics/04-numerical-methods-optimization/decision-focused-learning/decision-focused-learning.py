"""Decision-focused learning & the newsvendor: train the forecast for the order it drives.

An ice-cream kiosk orders tubs each morning; demand grows with temperature. A least-squares line forecasts the mean,
a decision-trained line minimises the newsvendor cost directly, and both are judged by the regret of their orders.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# --- knobs (same as on the page) ---------------------------------------
CU = 4.0           # cost of a lost sale per tub (underage), 0.5 .. 10
CO = 1.0           # cost of a leftover tub (overage), 0.5 .. 10
S = 15.0           # demand uncertainty: average standard deviation in tubs, 2 .. 30
H = 0.6            # how much the uncertainty grows with temperature, 0 .. 0.9 (0 = constant)
DAY = 25           # temperature of the day shown in the first panel, 10 .. 30
N_TRAIN, N_TEST = 100, 4000
SEED = 1

T0, T1 = 10.0, 30.0
TAU = CU / (CU + CO)                                   # critical ratio


def mean_demand(x): return 40 + 4 * (x - T0)           # 40 tubs at 10 °C, 120 at 30 °C
def sd_demand(x): return S * (1 - H + 2 * H * (x - T0) / (T1 - T0))
def cost(q, d): return np.where(d > q, CU * (d - q), CO * (q - d))   # the newsvendor cost of one day


def days(n, rng):
    x = rng.uniform(T0, T1, n)
    return x, np.maximum(0, mean_demand(x) + sd_demand(x) * rng.normal(size=n))


rng = np.random.default_rng(SEED)
x_tr, d_tr = days(N_TRAIN, rng)
x_te, d_te = days(N_TEST, rng)

# two-stage: least squares forecasts the mean; optional safety stock = the TAU-quantile of its residuals
b_ols, a_ols = np.polyfit(x_tr, d_tr, 1)
safety = np.quantile(d_tr - (a_ols + b_ols * x_tr), TAU)

# decision-trained line: smallest total newsvendor cost on the training days. The cost is a tilted absolute error,
# so (as in quantile regression) a best line passes through two training days: try every pair.
i, j = np.triu_indices(N_TRAIN, 1)
b_all = (d_tr[j] - d_tr[i]) / (x_tr[j] - x_tr[i])
a_all = d_tr[i] - b_all * x_tr[i]
total = cost(a_all[:, None] + b_all[:, None] * x_tr[None, :], d_tr[None, :]).sum(1)
a_dfl, b_dfl = a_all[total.argmin()], b_all[total.argmin()]

z = stats.norm.ppf(TAU)
models = {  # name: (colour, order as a function of temperature)
    "MSE-trained": ("C0", lambda x: a_ols + b_ols * x),
    "MSE + safety stock": ("C2", lambda x: a_ols + b_ols * x + safety),
    "decision-trained": ("C1", lambda x: a_dfl + b_dfl * x),
    "best possible": ("C6", lambda x: mean_demand(x) + sd_demand(x) * z),   # knows the true distribution
}
res = {}
for name, (_, f) in models.items():
    q = f(x_te)
    res[name] = dict(rmse=np.sqrt(np.mean((q - d_te) ** 2)), cost=cost(q, d_te).mean(), stockout=np.mean(d_te > q))
for r in res.values():
    r["regret"] = r["cost"] - res["best possible"]["cost"]

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
m, s = mean_demand(DAY), sd_demand(DAY)
q = np.linspace(max(0, m - 2.4 * s), m + 3.2 * s, 300)
short = s * (stats.norm.pdf((q - m) / s) - (q - m) / s * stats.norm.sf((q - m) / s))   # E (D - q)+
ecost = CU * short + CO * (q - m + short)
a0 = ax[0, 0]
a0.plot(q, ecost, "k", lw=2, label="expected cost of an order")
for name, (c, f) in models.items():
    a0.axvline(f(DAY), color=c, ls="--" if name == "best possible" else "-", label=name)
a0.set(xlabel=f"order q on a {DAY} °C day (tubs)", ylabel="expected cost", ylim=(0, 3.5 * ecost.min()),
       title=f"critical ratio {TAU:.2f}: best order {models['best possible'][1](DAY):.1f}, mean {m:.0f}")
a0.legend(fontsize=8)

a1 = ax[0, 1]
a1.scatter(x_tr, d_tr, s=10, color="0.6", label="training days")
grid = np.linspace(T0, T1, 50)
a1.plot(grid, mean_demand(grid), color="0.4", ls=":", label="true mean demand")
for name, (c, f) in models.items():
    a1.plot(grid, f(grid), color=c, ls="--" if name == "best possible" else "-", lw=2, label=name)
a1.set(xlabel="temperature (°C)", ylabel="demand (tubs)", title="orders as straight lines in the temperature")
a1.legend(fontsize=8)

names = list(models)[:3]
for k, (key, lab) in enumerate([("rmse", "forecast error RMSE (tubs)"), ("regret", "regret (extra cost per day)")]):
    b = ax[1, k]
    vals = [res[n][key] for n in names]
    b.bar(["MSE", "MSE+safety", "decision"], vals, color=[models[n][0] for n in names])
    for t, v in enumerate(vals):
        b.text(t, v, f"{v:.1f}", ha="center", va="bottom")
    b.set(ylabel=lab, title=lab.split(" (")[0] + " on 4,000 new days")

for name, r in res.items():
    print(f"{name:20s} RMSE {r['rmse']:5.1f}   cost/day {r['cost']:5.1f}   regret {r['regret']:5.2f}"
          f"   sold out on {r['stockout']:.0%} of days")
plt.show()
