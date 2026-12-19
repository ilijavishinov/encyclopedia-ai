"""Joint, marginal & conditional distributions: squash, slice, rescale.

Puts a joint density of two variables on a grid. Adding it up along one axis gives a
marginal; one column, rescaled to area 1, gives the conditional density at that x.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
JOINT = "gaussian"  # gaussian, clusters, banana, ring
X0 = 1.0            # condition on X = X0, -3 to 3
RHO = 0.7           # gaussian: correlation, -0.95 to 0.95
SEPARATION = 2.5    # clusters: distance between them, 0 to 3.5
CURVATURE = 0.8     # banana: c in Y = c (X^2 - 1) + noise, 0 to 1.2
RING_WIDTH = 0.3    # ring: thickness, 0.1 to 0.8


def normal(x, m=0.0, s=1.0):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def joint(x, y):
    """Density at (x, y), up to a constant factor."""
    if JOINT == "gaussian":
        return np.exp(-(x**2 - 2 * RHO * x * y + y**2) / (2 * (1 - RHO**2)))
    if JOINT == "clusters":
        s = SEPARATION
        return (0.6 * normal(x, -s / 3, 0.7) * normal(y, s / 2, 0.7)
                + 0.4 * normal(x, s / 3, 0.7) * normal(y, -s / 2, 0.7))
    if JOINT == "banana":                      # product rule: p(x) times p(y | x)
        return normal(x) * normal(y, CURVATURE * (x**2 - 1), 0.45)
    r = np.maximum(np.hypot(x, y), 0.4)        # spread over the circle of radius r; 1/r would blow up at 0
    return normal(r, 2, RING_WIDTH) / r


# --- compute: integrals are sums over the grid times the step ------------
# The plane is cut off at the edge of the map, so the arms of the banana end at y = 3.5.
grid = np.linspace(-3.5, 3.5, 161)
step = grid[1] - grid[0]
p_xy = joint(grid[:, None], grid[None, :])     # row i: x = grid[i], column j: y = grid[j]
volume = p_xy.sum() * step**2
p_xy = p_xy / volume                           # now the total volume is 1

p_x = p_xy.sum(axis=1) * step                  # marginals: add up the other variable
p_y = p_xy.sum(axis=0) * step
mean_y_given_x = (p_xy * grid).sum(axis=1) / np.maximum(p_xy.sum(axis=1), 1e-300)  # regression curve

raw_slice = joint(X0, grid) / volume           # the cut through the landscape at X0 ...
area = raw_slice.sum() * step                  # ... holds this much probability density ...
conditional = raw_slice / area                 # ... and is rescaled to area 1


def mean_and_sd(p):
    m = (grid * p).sum() * step
    return round(m, 9) + 0.0, np.sqrt(((grid - m) ** 2 * p).sum() * step)


def prob_positive(p):                          # the grid cell at 0 counts half
    return (p * np.heaviside(np.round(grid, 9), 0.5)).sum() * step


(mean_x, sd_x), (mean_y, sd_y) = mean_and_sd(p_x), mean_and_sd(p_y)
covariance = (p_xy * np.outer(grid - mean_x, grid - mean_y)).sum() * step**2
correlation = round(covariance / (sd_x * sd_y), 9) + 0.0
mean_0, sd_0 = mean_and_sd(conditional)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["px", "."], ["map", "py"], ["slice", "slice"]], figsize=(8, 10.5),
                             width_ratios=[5, 1], height_ratios=[0.8, 5, 2], layout="constrained")
m = ax["map"]
m.imshow(p_xy.T, origin="lower", extent=(-3.5, 3.5, -3.5, 3.5), aspect="auto", cmap="Blues")
visible = p_x > 2e-3
m.plot(grid[visible], mean_y_given_x[visible], "k--", lw=2, label="E[Y | X = x], the regression curve")
m.axvline(X0, color="C1", lw=2)
m.plot(X0 + 0.9 * conditional / conditional.max(), grid, color="C1", label=f"slice at x₀ = {X0:g} and p(y | x₀)")
m.plot(X0, mean_0, "o", color="C1", mec="white", ms=9)
m.set(xlabel="x", ylabel="y", xlim=(-3.5, 3.5), ylim=(-3.5, 3.5))
m.legend(loc="lower left", frameon=True)
m.grid(False)
ax["px"].fill_between(grid, p_x, color="C2", alpha=0.4)
ax["px"].set(title=f"{JOINT}: joint density with the marginals p(x) and p(y)", xlim=(-3.5, 3.5), xticks=[], yticks=[])
ax["py"].fill_betweenx(grid, p_y, color="C2", alpha=0.4)
ax["py"].set(ylim=(-3.5, 3.5), xticks=[], yticks=[])

s = ax["slice"]
s.plot(grid, conditional, color="C1", lw=2.5, label=f"conditional p(y | x₀ = {X0:g}), area 1")
s.fill_between(grid, conditional, color="C1", alpha=0.25)
s.plot(grid, p_y, "--", color="C2", lw=2, label="marginal p(y), area 1")
s.plot(grid, raw_slice, ":", color="0.3", lw=2, label=f"raw slice p(x₀, y), area {area:.3f}")
s.set(xlabel="y", ylabel="density", xlim=(-3.5, 3.5), ylim=(0, 1.4 * max(conditional.max(), p_y.max())))
s.legend(loc="upper left")

print(f"p(x0), the area of the raw slice   {area:.3f}")
print(f"{'':<35}given X = {X0:<6g}overall")
print(f"{'mean of Y':<35}{mean_0:<16.3f}{mean_y:.3f}")
print(f"{'standard deviation of Y':<35}{sd_0:<16.3f}{sd_y:.3f}")
print(f"{'P(Y > 0)':<35}{prob_positive(conditional):<16.3f}{prob_positive(p_y):.3f}")
print(f"correlation of X and Y             {correlation:.3f}")
plt.show()
