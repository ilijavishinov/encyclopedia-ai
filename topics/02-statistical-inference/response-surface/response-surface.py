"""Response surface methodology: climbing a hill you cannot see.

Looks for the best temperature and time of a reaction with few noisy runs: fit a plane,
walk uphill along its slope, and near the top fit a dome and read off its peak.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TILT = 0.7               # 0 to 0.9: how strongly temperature and time interact (a tilted ridge)
NOISE = 1.0              # standard deviation of one run, in points of yield
HALF_WIDTH = 0.6         # half-width h of the small test square
START = (-2.6, -2.4)     # starting settings in coded units
SEED = 3

LIMIT, TOP = 4.0, np.array([1.4, 1.2])
CORNERS = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]])
CENTRE = np.zeros((3, 2))                               # three repeated centre runs
AXIAL = np.sqrt(2) * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
rng = np.random.default_rng(SEED)
runs = []                                               # (settings, measured yield, kind)


def true_yield(x):
    """The hidden surface: a tilted hill with its top (90) at TOP."""
    a, b = np.moveaxis(np.asarray(x) - TOP, -1, 0)
    return 90 * np.exp(-(a**2 - 2 * TILT * a * b + b**2) / (1 - TILT**2) / 32)


def measure(points, kind):
    points = np.clip(np.atleast_2d(points), -LIMIT, LIMIT)
    y = true_yield(points) + NOISE * rng.normal(size=len(points))
    runs.extend((x, value, kind) for x, value in zip(points, y))
    return y


def quadratic_terms(z):
    a, b = np.asarray(z).T
    return np.c_[np.ones_like(a), a, b, a**2, b**2, a * b]


def walk(start, uphill, start_yield):
    """Single runs along the steepest direction until the yield has dropped twice. Returns the best point."""
    best, best_yield, drops = start, start_yield, 0
    for k in range(1, 15):
        x = np.clip(start + uphill * max(0.5, HALF_WIDTH) * k, -LIMIT, LIMIT)
        y = measure(x, "steepest ascent")[0]
        if y > best_yield:
            best, best_yield = x, y
        drops = drops + 1 if y < best_yield - 0.5 * noise else 0
        if drops == 2 or np.abs(x).max() >= LIMIT:
            break
    return best


def fit_dome(centre):
    """Least-squares quadratic through the designed runs near the centre. Returns coefficients, best point."""
    near = [(x, y) for x, y, kind in runs
            if kind != "steepest ascent" and np.hypot(*(x - centre)) < 1.5 * HALF_WIDTH]
    z = np.array([(x - centre) / HALF_WIDTH for x, _ in near])
    w = np.linalg.lstsq(quadratic_terms(z), np.array([y for _, y in near]), rcond=None)[0]
    B = np.array([[w[3], w[5] / 2], [w[5] / 2, w[4]]])
    if np.linalg.eigvalsh(B).max() < 0:                 # bends down in all directions: a peak
        peak = -0.5 * np.linalg.solve(B, w[1:3])
        if np.hypot(*peak) <= 2:                        # only trust it close to the tested area
            return w, peak, True
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    edge = 2 * np.c_[np.cos(angles), np.sin(angles)]    # otherwise: best point on a circle around it
    return w, edge[np.argmax(quadratic_terms(edge) @ w)], False


# --- phase 1: planes and steepest ascent --------------------------------
centre, noise = np.array(START, float), max(NOISE, 0.05)
for round_ in range(1, 6):
    corners = measure(centre + HALF_WIDTH * CORNERS, "small design")
    middle = measure(centre + CENTRE, "small design")
    slope = CORNERS.T @ corners / 4                     # change in yield per half-width
    steepness, curvature = np.hypot(*slope), corners.mean() - middle.mean()
    print(f"round {round_}: centre ({centre[0]:.2f}, {centre[1]:.2f}), "
          f"slope {steepness:.1f}, curvature {curvature:.1f}")
    bent = abs(curvature) > 2 * noise * np.sqrt(1 / 4 + 1 / 3) and abs(curvature) > 0.7 * steepness
    if steepness < 2 * noise / 2 or bent or round_ == 5:
        break                                           # slope lost in the noise, or a plane no longer fits
    centre = walk(centre, slope / steepness, middle.mean())

# --- phase 2: central composite design and a dome ------------------------
for attempt in range(3):
    if attempt > 0:
        measure(centre + HALF_WIDTH * np.vstack([CORNERS, CENTRE]), "small design")
    measure(centre + HALF_WIDTH * AXIAL, "axial points")
    dome_centre, (w, best, found) = centre, fit_dome(centre)
    centre = np.clip(centre + HALF_WIDTH * best, -LIMIT, LIMIT)
    if found:
        break

# for comparison: tune temperature, then time, then stop (even without noise)
grid = np.linspace(-LIMIT, LIMIT, 401)
temperature = grid[np.argmax(true_yield(np.c_[grid, np.full(401, START[1])]))]
one_by_one = np.array([temperature, grid[np.argmax(true_yield(np.c_[np.full(401, temperature), grid]))]])

# --- draw ---------------------------------------------------------------
degrees, minutes = (lambda a: 160 + 10 * a), (lambda b: 60 + 10 * b)
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5), width_ratios=[1.35, 1], layout="constrained")
mesh = np.stack(np.meshgrid(grid, grid), -1)
left.contourf(degrees(grid), minutes(grid), true_yield(mesh), levels=20, alpha=0.6)
zoom = (mesh - dome_centre) / HALF_WIDTH
dome = (quadratic_terms(zoom.reshape(-1, 2)) @ w).reshape(401, 401)
dome = np.where(np.hypot(*np.moveaxis(zoom, -1, 0)) < 2.4, dome, np.nan)
left.contour(degrees(grid), minutes(grid), dome, colors="C5",
             levels=np.nanmax(dome) + np.array([-8, -4, -2, -1, -0.3]))
for kind, color in [("small design", "C0"), ("steepest ascent", "C3"), ("axial points", "C2")]:
    points = np.array([x for x, _, k in runs if k == kind]).reshape(-1, 2)   # may be empty
    left.plot(degrees(points[:, 0]), minutes(points[:, 1]), "o", color=color, mec="white", ms=6, label=kind)
    numbered = [(i, y) for i, (_, y, k) in enumerate(runs, 1) if k == kind]
    right.plot(*np.array(numbered).reshape(-1, 2).T, "o", color=color)
left.plot(degrees(centre[0]), minutes(centre[1]), "o", ms=14, mfc="none", mec="C1", mew=2.2,
          label="final setting")
left.plot(degrees(one_by_one[0]), minutes(one_by_one[1]), "x", color="C6", ms=10, mew=3,
          label="one variable at a time")
left.set(title="hidden surface (blue), runs, fitted dome (green lines)",
         xlabel="temperature (°C)", ylabel="time (min)")
left.legend(loc="lower center", bbox_to_anchor=(0.5, -0.3), ncols=3)
right.axhline(90, color="0.4", ls="--", lw=1, label="true maximum")
right.set(title="measured yield of every run", xlabel="run number", ylabel="yield", ylim=(0, 100))
right.legend(loc="lower right")

print(f"runs used                  {len(runs)}")
print(f"final setting              {degrees(centre[0]):.0f} °C, {minutes(centre[1]):.0f} min")
print(f"true yield there           {true_yield(centre):.1f}   (maximum 90)")
print(f"one variable at a time     {true_yield(one_by_one):.1f}")
plt.show()
