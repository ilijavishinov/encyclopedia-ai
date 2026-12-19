"""Error analysis by segment: who pays for a good average?

Simulates house prices in three regions (the small region C has its own price per m²), fits a
linear model, and splits its mean absolute error into slices with bootstrap intervals.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MODEL = "size only"       # size only, region offsets, line per region
SLICE_BY = "region"       # region, size, region x size
MINORITY_SHARE = 0.10     # share of region C, 0.03 to 0.30
HETEROSCEDASTICITY = 0.6  # 0 = same noise everywhere, 1 = noise grows strongly with size
SEED = 77

N, N_BOOT = 1200, 300
PRICE = {"A": (40, 2.0), "B": (55, 2.2), "C": (20, 3.4)}  # intercept (k€), price per m² (k€)
COLORS = {"A": "C0", "B": "C2", "C": "C1"}


def simulate(rng):
    share_b = (1 - MINORITY_SHARE) * 0.35
    region = rng.choice(list("ABC"), size=N, p=[1 - MINORITY_SHARE - share_b, share_b, MINORITY_SHARE])
    size = 40 + 160 * rng.uniform(size=N) ** 1.3
    intercept, slope = np.array([PRICE[r] for r in region]).T
    noise_sd = 15 + HETEROSCEDASTICITY * 0.35 * size
    return region, size, intercept + slope * size + rng.normal(size=N) * noise_sd


def features(region, size):
    """Columns of the linear model: what the model is able to see."""
    one_hot = np.column_stack([region == r for r in "ABC"]).astype(float)
    if MODEL == "size only":
        return np.column_stack([np.ones(len(size)), size])
    if MODEL == "region offsets":             # parallel lines: same slope, own intercept
        return np.column_stack([one_hot, size])
    return np.column_stack([one_hot, one_hot * size[:, None]])  # own intercept and own slope


def slice_names():
    """The segment of every house."""
    if SLICE_BY == "region":
        return np.char.add("region ", region)
    if SLICE_BY == "size":
        edges = np.quantile(size, [0.2, 0.4, 0.6, 0.8])
        return np.array([f"size Q{q + 1}" for q in np.searchsorted(edges, size)])
    return np.array([f"{r}, {'small' if s < 110 else 'large'}" for r, s in zip(region, size)])


def bootstrap_interval(e, rng):
    """Resample the cases of one slice with replacement; the spread of the means is the uncertainty."""
    means = rng.choice(e, size=(N_BOOT, len(e))).mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
region, size, price = simulate(rng)
weights = np.linalg.lstsq(features(region, size), price, rcond=None)[0]
error = abs(price - features(region, size) @ weights)
segment = slice_names()
rows = []
for name in np.unique(segment):
    e = error[segment == name]
    rows.append((name, len(e), e.mean(), *bootstrap_interval(e, rng)))
rows.sort(key=lambda row: row[2])             # worst slice last = at the top of the bar chart

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8), height_ratios=[1.25, 1], layout="constrained")
for r in "ABC":
    mask, grid = region == r, np.linspace(40, 200, 50)
    top.scatter(size[mask], price[mask], s=14 if r == "C" else 7, alpha=0.8 if r == "C" else 0.35,
                color=COLORS[r], label=f"region {r} (n = {mask.sum()})")
    line = features(np.full(50, r), grid) @ weights
    top.plot(grid, line, color=COLORS[r], lw=2.5, label=f"prediction for {r}")
top.set(title=f"model: {MODEL}", xlabel="size (m²)", ylabel="price (k€)")
top.legend(loc="upper left")

for i, (name, n, mae, lo, hi) in enumerate(rows):
    letter = name.removeprefix("region ")[0]
    bottom.barh(i, mae, 0.65, color=COLORS.get(letter, "C0"), alpha=0.75)
    bottom.errorbar(mae, i, xerr=[[mae - lo], [hi - mae]], color="k", capsize=5)
bottom.axvline(error.mean(), color="k", ls="--", label=f"overall MAE = {error.mean():.1f}")
bottom.set(title="error per slice, with 95% bootstrap interval", xlabel="MAE (k€)",
           yticks=range(len(rows)), yticklabels=[f"{name}\nn = {n}" for name, n, *_ in rows])
bottom.grid(False, axis="y")
bottom.legend(loc="lower right", frameon=True)

print(f"model {MODEL!r}: overall MAE {error.mean():.1f}")
for name, n, mae, lo, hi in reversed(rows):
    print(f"{name:<10} n = {n:<5} MAE {mae:6.1f}  [{lo:.1f}, {hi:.1f}]  {mae / error.mean():.2f} x overall")
print(f"size-weighted average of the slices: {sum(n * mae for _, n, mae, *_ in rows) / N:.1f}")
plt.show()
