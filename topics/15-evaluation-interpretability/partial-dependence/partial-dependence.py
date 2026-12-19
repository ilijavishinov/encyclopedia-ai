"""Partial dependence, ICE and ALE plots.

Asks a black box what a drug dose does: force one dose on every patient and average (PDP),
keep one line per patient (ICE), or add up small local changes only (ALE).
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BLACK_BOX = "crossing"  # crossing (helps some, harms others), cliff (wild where dose >> marker), additive
CENTRED = False         # True: centred ICE, all lines start at 0
RHO = 0.0               # correlation of dose and marker, 0 to 0.95
DOSE = 7.0              # the dose forced on everybody in the lower left plot
SEED = 12
N, BINS = 400, 12


def sigmoid(t):
    return 1 / (1 + np.exp(-t))


BOXES = {
    "crossing": lambda x, z: 50 + 7 * (x - 5) * np.tanh(0.9 * (z - 5)),
    "cliff": lambda x, z: 35 + 4 * x + 1.5 * z + 60 * sigmoid(3 * (x - z - 3.5)),
    "additive": lambda x, z: 25 + 40 * sigmoid(1.3 * (x - 4)) + 3 * z,
}
f = BOXES[BLACK_BOX]
rng = np.random.default_rng(SEED)
a, b = rng.normal(size=(2, N))
dose = np.clip(5 + 2 * a, 0.05, 9.95)
marker = np.clip(5 + 2 * (RHO * a + np.sqrt(1 - RHO**2) * b), 0.05, 9.95)


def ice_lines(grid):
    """One row per patient: predictions when this patient's dose is overwritten by every grid value."""
    return f(grid[None, :], marker[:, None])


def ale_curve():
    """Accumulated local effects: patients are moved only to the two edges of their own dose bin."""
    edges = np.quantile(dose, np.linspace(0, 1, BINS + 1))
    which = np.clip(np.searchsorted(edges, dose, side="right") - 1, 0, BINS - 1)
    change = f(edges[which + 1], marker) - f(edges[which], marker)
    steps = np.array([change[which == k].mean() for k in range(BINS)])
    curve = np.r_[0, np.cumsum(steps)]
    middle = (curve[:-1] + curve[1:]) / 2
    return edges, curve - np.average(middle, weights=np.bincount(which, minlength=BINS)) + f(dose,
                                                                                             marker).mean()


# --- compute ------------------------------------------------------------
grid = np.linspace(0, 10, 61)
lines = ice_lines(grid)
if CENTRED:
    lines = lines - lines[:, :1]
pdp = lines.mean(0)
edges, ale = ale_curve()

# does a patient copy with the forced dose have any real patient within distance 1?
distance2 = (dose[None, :] - DOSE) ** 2 + (marker[None, :] - marker[:, None]) ** 2
lonely = distance2.min(1) >= 1

low, high = ice_lines(np.array([2.0, 8.0])).T

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(9, 7.5), layout="constrained")
for line, z in zip(lines[:60], marker):
    ax[0, 0].plot(grid, line, lw=0.8, alpha=0.6, color=plt.cm.RdBu_r(np.clip((z - 5) / 6.4 + 0.5, 0, 1)))
ax[0, 0].plot(grid, pdp, "k", lw=3, label="PDP = average of the lines")
ax[0, 0].axvline(DOSE, color="k", ls="--", lw=1)
ax[0, 0].plot(dose, np.full(N, lines[:60].min()), "|", color="0.6", ms=8, label="real doses")
ax[0, 0].set(title="ICE lines (red: high marker, blue: low)", xlabel="dose",
             ylabel="change in prediction" if CENTRED else "predicted recovery")
ax[0, 0].legend()

pdp_raw = ice_lines(grid).mean(0)
ax[0, 1].plot(grid, pdp_raw, "k", lw=3, label="PDP")
ax[0, 1].plot(edges, ale, "o-", color="C2", lw=2.5, ms=4, label=f"ALE ({BINS} bins)")
ax[0, 1].set(title="PDP and ALE", xlabel="dose", ylabel="predicted recovery")
ax[0, 1].set_ylim(min(pdp_raw.min(), ale.min(), pdp_raw[30] - 20) - 2,
                  max(pdp_raw.max(), ale.max(), pdp_raw[30] + 20) + 2)
ax[0, 1].legend()

heat = f(grid[None, :], grid[:, None])
k = np.clip(np.searchsorted(edges, DOSE) - 1, 0, BINS - 1)
in_bin = (dose >= edges[k]) & (dose <= edges[k + 1])
for panel, title in [(ax[1, 0], f"PDP: everybody moved to dose {DOSE:g}"),
                     (ax[1, 1], "ALE: one bin, moved to its edges")]:
    panel.imshow(heat, origin="lower", extent=(0, 10, 0, 10), cmap="Blues", alpha=0.55, aspect="auto")
    panel.plot(dose, marker, ".", color="0.35", ms=4)
    panel.grid(False)
    panel.set(title=title, xlabel="dose", ylabel="marker", xlim=(0, 10), ylim=(0, 10))
ax[1, 0].scatter(np.full(N, DOSE)[~lonely], marker[~lonely], s=14, color="C2",
                 label="copy near real patients")
ax[1, 0].scatter(np.full(N, DOSE)[lonely], marker[lonely], s=14, color="C7", label="no real patient nearby")
ax[1, 0].legend(loc="upper left")
ax[1, 1].hlines(marker[in_bin], edges[k], edges[k + 1], color="C2", lw=1.2)

print(f"black box                       {BLACK_BOX}, correlation {RHO}")
print(f"PDP change, dose 2 -> 8         {high.mean() - low.mean():.1f}")
print(f"ALE change, dose 2 -> 8         {np.interp(8, edges, ale) - np.interp(2, edges, ale):.1f}")
print(f"size of one patient's change    {np.abs(high - low).mean():.1f}")
print(f"copies with no real patient     {lonely.mean():.0%} at dose {DOSE:g}")
plt.show()
