"""Statistical process control: Shewhart, EWMA & CUSUM charts.

Calibrates three control charts to the same false-alarm rate with a Markov chain, runs
them on one simulated process, and compares how fast they detect shifts of any size.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
CHANGE = "step"       # step, drift, spike
SHIFT = 1.0           # size of the change in standard deviations
ARL0 = 372            # average number of points between false alarms
LAMBDA = 0.2          # EWMA: weight of the newest point
ALLOWANCE = 0.5       # CUSUM: deviations smaller than this do not count
SEED = 3
T, T0 = 120, 40


# --- average run lengths ------------------------------------------------
def steps_to_absorption(P):
    """Expected number of steps before a Markov chain leaves its transient states."""
    return np.linalg.solve(np.eye(len(P)) - P, np.ones(len(P)))


def arl_shewhart(limit, shift):
    return 1 / (norm.sf(limit - shift) + norm.cdf(-limit - shift))


def arl_ewma(limit, shift, m=101):
    if LAMBDA == 1:
        return arl_shewhart(limit, shift)
    edge = limit * np.sqrt(LAMBDA / (2 - LAMBDA))
    w = 2 * edge / m                                        # cut the in-control zone into m cells
    cell = -edge + (np.arange(m) + 0.5) * w
    carry = (1 - LAMBDA) * cell[:, None]
    P = norm.cdf((cell + w / 2 - carry) / LAMBDA - shift) - norm.cdf((cell - w / 2 - carry) / LAMBDA - shift)
    return steps_to_absorption(P)[m // 2]


def arl_cusum(h, shift, m=80):
    def one_sided(d):
        w = 2 * h / (2 * m - 1)
        i, j = np.arange(m)[:, None], np.arange(m)
        upper = norm.cdf((j - i + 0.5) * w + ALLOWANCE - d)
        lower = np.where(j == 0, 0, norm.cdf((j - i - 0.5) * w + ALLOWANCE - d))     # everything below 0 becomes 0
        return steps_to_absorption(upper - lower)[0]
    return 1 / (1 / one_sided(shift) + 1 / one_sided(-shift))


# --- compute ------------------------------------------------------------
limits = {"Shewhart": norm.isf(1 / ARL0 / 2),
          "EWMA": brentq(lambda x: arl_ewma(x, 0) - ARL0, 0.5, 4.5),
          "CUSUM": brentq(lambda x: arl_cusum(x, 0) - ARL0, 0.1, 25)}
arl = {"Shewhart": arl_shewhart, "EWMA": arl_ewma, "CUSUM": arl_cusum}

z = np.random.default_rng(SEED).normal(size=T)              # already standardised: (x - mean) / sd
t = np.arange(T)
z += {"step": SHIFT * (t >= T0), "drift": SHIFT * np.clip((t - T0) / 50, 0, 1), "spike": SHIFT * (t == T0)}[CHANGE]
ewma, up, down = np.zeros(T), np.zeros(T), np.zeros(T)
for i in t:
    e, p, m = (ewma[i - 1], up[i - 1], down[i - 1]) if i else (0, 0, 0)
    ewma[i] = LAMBDA * z[i] + (1 - LAMBDA) * e
    up[i] = max(0, p + z[i] - ALLOWANCE)                    # evidence for an upward shift
    down[i] = max(0, m - z[i] - ALLOWANCE)                  # evidence for a downward shift
ewma_limit = limits["EWMA"] * np.sqrt(LAMBDA / (2 - LAMBDA))
alarm = {"Shewhart": abs(z) > limits["Shewhart"], "EWMA": abs(ewma) > ewma_limit,
         "CUSUM": np.maximum(up, down) > limits["CUSUM"]}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(4, 1, figsize=(9, 10), height_ratios=[1, 1, 1, 1.5], layout="constrained")
panels = [("Shewhart", [z], [-limits["Shewhart"], limits["Shewhart"]]), ("EWMA", [ewma], [-ewma_limit, ewma_limit]),
          ("CUSUM", [up, down], [limits["CUSUM"]])]
for a, colour, (name, curves, lines) in zip(ax, ["C0", "C6", "C1"], panels):
    for curve, c in zip(curves, [colour, "C3"]):
        a.plot(t, curve, color=c, lw=1.4)
        hit = alarm[name] & (curve == np.max(curves, axis=0))
        a.plot(t[hit], curve[hit], "o", color="C7", ms=4)
    for y in lines:
        a.axhline(y, color="C7", ls="--", lw=1.2)
    a.axvline(T0, color="0.5", ls=":")
    late = np.flatnonzero(alarm[name][T0:])
    a.set_title(f"{name}: " + (f"first alarm {late[0] + 1} points after" if len(late) else "no alarm after") + " the change")
    a.grid(False)
ax[2].set_ylim(0, min(3 * limits["CUSUM"], 1.05 * max(up.max(), 1.2 * limits["CUSUM"])))
shifts = np.linspace(0, 4, 33)
for (name, f), colour, dash in zip(arl.items(), ["C0", "C6", "C1"], ["-", "-", "--"]):
    ax[3].semilogy(shifts, [f(limits[name], s) for s in shifts], color=colour, ls=dash, label=name)
ax[3].axvline(SHIFT, color="k", ls=":", lw=1)
ax[3].set(title=f"average delay at equal false-alarm rate (1 in {ARL0})", xlabel="size of the shift (in sd)",
          ylabel="points to alarm")
ax[3].legend()

print(f"limits: Shewhart {limits['Shewhart']:.2f}, EWMA {limits['EWMA']:.2f} sd, CUSUM h = {limits['CUSUM']:.2f}")
print("shift   " + "".join(f"{name:>10}" for name in arl))
for s in sorted({0, 0.5, 1, 2, 3, SHIFT}):
    print(f"{s:<8}" + "".join(f"{f(limits[name], s):>10.1f}" for name, f in arl.items()))
plt.show()
