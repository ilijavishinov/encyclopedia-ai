"""Log-normal & Pareto: multiplicative growth and power laws.

3000 agents multiply their size by a random factor at every step. Without a floor the sizes become
log-normal; with a floor at 1 the very same growth settles into a power law.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# --- knobs (same as on the page) ---------------------------------------
PROCESS = "free"   # "free" (no floor, Gibrat) or "floor" (nobody can fall below size 1, Champernowne)
SIGMA = 0.2        # volatility of log-growth per step, 0.05 to 0.5
DRIFT = 0.0        # downward drift delta of log-growth per step; for "floor" try SIGMA = 0.25, DRIFT = 0.036
STEPS = 600
AGENTS = 3000
SEED = 17


def simulate(rng):
    """Log-size of every agent after STEPS random percentage changes."""
    log_w = np.zeros(AGENTS)                       # everybody starts at size 1
    for _ in range(STEPS):
        log_w += rng.normal(-DRIFT, SIGMA, AGENTS)  # multiplying sizes = adding logs
        if PROCESS == "floor":
            log_w = abs(log_w)                      # whoever falls below the floor bounces back up
    return np.sort(log_w)


def hill(log_w, top=0.1):
    """Tail index alpha from the largest values: 1 / (mean log-excess over the threshold)."""
    k = int(len(log_w) * top)
    return 1 / np.mean(log_w[-k:] - log_w[-k - 1])


def top_share(sizes, q):
    """Share of the total held by the largest fraction q (sizes sorted upwards)."""
    return sizes[round(len(sizes) * (1 - q)):].sum() / sizes.sum()


# --- compute ------------------------------------------------------------
log_w = simulate(np.random.default_rng(SEED))
sizes = np.exp(log_w)
decades = log_w / np.log(10)                         # log10 of the size, for the axes
survival = (AGENTS - np.arange(AGENTS)) / AGENTS     # fraction of agents at least this big
alpha = 2 * DRIFT / SIGMA**2                         # solves E[exp(alpha * growth)] = 1
balanced = PROCESS == "floor" and DRIFT > 0          # without downward drift nothing balances the growth
spread = SIGMA * np.sqrt(STEPS)                      # sd of the log-size without a floor

# --- draw ---------------------------------------------------------------
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
low, high = min(decades[0], 0 if PROCESS == "floor" else -1), max(decades[-1], 1)
left.hist(decades, np.linspace(low, high, 51), density=True, color="C0", alpha=0.45, label=f"{AGENTS} agents")
bar_top = left.get_ylim()[1]
x = np.linspace(low, high, 300)
if PROCESS == "free":
    left.plot(x, norm.pdf(x * np.log(10), -DRIFT * STEPS, spread) * np.log(10), color="C2", lw=2.2,
              label="log-normal: N(−δt, σ²t) on the log scale")
elif balanced:
    left.plot(x, alpha * np.log(10) * np.exp(-alpha * x * np.log(10)), color="C1", lw=2.2,
              label=f"stationary: exponential, α = {alpha:.2f}")
left.set(title=f"size distribution after {STEPS} steps", xlabel="log₁₀ size", ylabel="density",
         ylim=(0, 1.25 * bar_top))
left.legend(loc="upper right")

start = 0 if PROCESS == "floor" else np.floor(decades[AGENTS // 2])
x = np.linspace(start, max(start + 1, decades[-1] + 0.2), 300)
right.plot(decades, np.log10(survival), color="C0", lw=2.4, label="simulated agents")
if PROCESS == "free":
    right.plot(x, norm.logsf(x * np.log(10), -DRIFT * STEPS, spread) / np.log(10), "--", color="C2",
               label="log-normal survival (bends down)")
elif balanced:
    right.plot(x, -alpha * x, "--", color="C1", label=f"Pareto: straight line, slope −{alpha:.2f}")
right.set(title="log-log survival plot", xlabel="log₁₀ x", ylabel="log₁₀ P(size > x)",
          xlim=(x[0], x[-1]), ylim=(-np.log10(AGENTS) - 0.3, 0.1))
right.legend(loc="upper right")

print(f"process               {PROCESS}, sigma = {SIGMA}, delta = {DRIFT}, {STEPS} steps")
print(f"alpha = 2δ/σ²         {f'{alpha:.2f}' if balanced else '- (needs the floor and a downward drift)'}")
print(f"Hill estimate         {hill(log_w):.2f}   (from the top 10%)")
pareto = f"   Pareto {0.2 ** (1 - 1 / alpha):.1%}" if balanced and alpha > 1 else ""
print(f"top 20% share         {top_share(sizes, 0.2):.1%}{pareto}")
print(f"top 1% share          {top_share(sizes, 0.01):.1%}")
theory = f"   theory {np.exp(spread**2 / 2):,.0f}" if PROCESS == "free" else ""
print(f"mean / median         {sizes.mean() / sizes[AGENTS // 2]:,.2f}{theory}")
plt.show()
