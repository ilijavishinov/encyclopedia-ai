"""Hamiltonian Monte Carlo: proposals that roll along the target.

Gives the current point a random push, simulates its frictionless motion on the surface
-log p with the leapfrog integrator, and accepts or rejects the end point. Random-walk
Metropolis gets the same number of steps for comparison.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TARGET = "banana"  # banana, gauss (correlation 0.95), funnel
EPS = 0.12         # leapfrog step size, 0.01 to 0.6
LEAPFROG = 25      # leapfrog steps per proposal, 1 to 80
PROPOSALS = 300    # the page starts with 30; Run stops at 1500
SEED = 2
RW_STEP = 0.25     # step size of random-walk Metropolis


def banana(q):     # each target returns U = -log p (up to a constant) and its gradient
    x, y = q
    e = y - 0.25 * x**2 + 1
    return x**2 / 8 + 2 * e**2, np.array([x / 4 - 2 * x * e, 4 * e])


def gauss(q, rho=0.95):
    x, y = q
    s = 1 - rho**2
    return (x**2 - 2 * rho * x * y + y**2) / (2 * s), np.array([x - rho * y, y - rho * x]) / s


def funnel(q):     # y ~ N(0, 1.5²) sets the width of x: x ~ N(0, e^y)
    x, y = q
    w = np.exp(-y)
    return y**2 / 4.5 + x**2 * w / 2 + y / 2, np.array([x * w, y / 2.25 - x**2 * w / 2 + 0.5])


target = {"banana": banana, "gauss": gauss, "funnel": funnel}[TARGET]
rng = np.random.default_rng(SEED)


def leapfrog(q, r):
    """Follow the motion for LEAPFROG steps. Returns all positions and the total energy at each."""
    u, grad = target(q)
    path, energy = [q], [u + r @ r / 2]
    for _ in range(LEAPFROG):
        r = r - EPS / 2 * grad         # half kick
        q = q + EPS * r                # full drift
        u, grad = target(q)
        r = r - EPS / 2 * grad         # half kick
        path.append(q)
        energy.append(u + r @ r / 2)
        if not energy[-1] - energy[0] < 1000:
            break                      # diverged: this proposal is certainly rejected
    return np.array(path), np.array(energy)


def accept(energy_gain):
    return np.isfinite(energy_gain) and rng.random() < np.exp(-max(energy_gain, 0))


# --- run both samplers ----------------------------------------------------
q = np.array([0.0, 0.0] if TARGET == "funnel" else [0.0, -1.0])
walk, walk_accepted = [q], 0
samples, accepted, errors = [], 0, []
with np.errstate(all="ignore"):        # a diverging trajectory may overflow; it is rejected anyway
    for _ in range(PROPOSALS):
        path, energy = leapfrog(q, rng.normal(size=2))
        errors.append(abs(energy[-1] - energy[0]))
        if accept(energy[-1] - energy[0]):
            q = path[-1]
            accepted += 1
        samples.append(q)              # a rejected proposal repeats the old point

        for _ in range(LEAPFROG):      # same budget for random-walk Metropolis
            here = walk[-1]
            new = here + rng.normal(0, RW_STEP, 2)
            if accept(target(new)[0] - target(here)[0]):
                here = new
                walk_accepted += 1
            walk.append(here)
samples, walk = np.array(samples), np.array(walk)

# --- draw ---------------------------------------------------------------
xlim, ylim = ((-6, 6), (-5, 5)) if TARGET == "funnel" else ((-5, 5), (-3.5, 4.5))
grid = np.meshgrid(np.linspace(*xlim, 250), np.linspace(*ylim, 250))
density = np.exp(-target(np.array(grid))[0])

fig = plt.figure(figsize=(10.5, 7), layout="constrained")
ax = fig.subplot_mosaic([["hmc", "rw"], ["energy", "trace"]], height_ratios=[1.9, 1])
for key in ("hmc", "rw"):
    ax[key].imshow(density, origin="lower", extent=(*xlim, *ylim), vmax=2 * density.max())
    ax[key].set(xlabel="x", ylabel="y", xlim=xlim, ylim=ylim)
    ax[key].grid(False)
ax["hmc"].plot(*samples.T, ".", color="C2", ms=5, label="HMC samples")
ax["hmc"].plot(*path.T, ".-", color="C1", lw=2, ms=5, label="latest trajectory")
ax["hmc"].plot(*path[-1], "o", color="C1", mec="k", ms=8, label="its end = the proposal")
ax["hmc"].set_title(f"HMC on {TARGET}: ε = {EPS:g}, L = {LEAPFROG}")
last = walk[-1000:]
ax["rw"].plot(*last.T, "-", color="0.35", lw=0.7, label=f"last {len(last)} steps")
ax["rw"].set_title("random-walk Metropolis, same budget")
ax["energy"].plot(energy, color="C1", lw=2)
ax["energy"].set(title="energy along the latest trajectory (flat = accurate)", xlabel="leapfrog step",
                 ylabel="H", ylim=(energy.min() - 0.2, min(np.nanmax(energy), energy.min() + 50) + 0.2))
ax["trace"].plot(samples[:, 0], color="C2", lw=1, label="HMC")
ax["trace"].plot(walk[LEAPFROG::LEAPFROG, 0], color="0.35", lw=1, label="random walk")
ax["trace"].set(title="x after every proposal", xlabel=f"proposal (= {LEAPFROG} gradient steps)", ylabel="x")
for key in ("hmc", "rw", "trace"):
    ax[key].legend(loc="best", ncols=2 if key == "trace" else 1)

print(f"HMC proposals              {PROPOSALS}")
print(f"HMC acceptance             {accepted / PROPOSALS:.0%}")
print(f"energy error |ΔH|          {errors[-1]:.3g} (last), {np.median(errors):.3g} (median)")
print(f"RW-Metropolis acceptance   {walk_accepted / (PROPOSALS * LEAPFROG):.0%}")
plt.show()
