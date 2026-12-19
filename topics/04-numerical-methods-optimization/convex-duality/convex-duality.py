"""Convex duality: prices instead of constraints.

Minimises f(x) subject to x <= c by charging a price for every unit of
violation, and shows when the best price closes the gap and when it cannot.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PROBLEM = "convex"  # convex, non-convex
PRICE = 0.8         # lambda (0 to 3): shown in the first two panels, and the start of dual ascent
LEVEL = 0.5         # c (-0.5 to 1.5): feasible means x <= c
STEP_SIZE = 0.5     # of dual ascent
MAX_PRICE = 3.0

if PROBLEM == "convex":
    def f(x): return 0.5 * (x - 2)**2 + 0.2
else:               # two wells
    def f(x): return (x + 1)**2 * (x - 2)**2 / 4 - 0.5 * x + 1.2

x = np.linspace(-2.6, 4.2, 1400)


def g(x):
    """The constraint function: g(x) <= 0 means feasible."""
    return x - LEVEL


def dual(price):
    """Ignore the constraint but pay for violating it. Returns the cheapest x and its total cost d(price)."""
    cost = f(x) + price * g(x)
    i = cost.argmin()
    return x[i], cost[i]


def primal():
    """The real constrained problem: the best feasible point (the boundary itself is a candidate)."""
    feasible = np.r_[LEVEL, x[x <= LEVEL]]
    return feasible[f(feasible).argmin()], f(feasible).min()


def dual_ascent(price, max_steps=40):
    """Raise the price while the constraint is violated, lower it while there is slack."""
    path = [price]
    for _ in range(max_steps):
        violation = g(dual(price)[0])                 # this is also the slope of d at this price
        new = np.clip(price + STEP_SIZE * violation, 0, MAX_PRICE)
        price = round(float(new), 2)                  # the page's price slider moves in steps of 0.01
        path.append(price)
        if path[-1] == path[-2]:
            break
    return np.array(path)


# --- compute ------------------------------------------------------------
x_best, p_star = primal()
x_lag, d_price = dual(PRICE)
prices = np.linspace(0, MAX_PRICE, 121)
d = np.array([dual(price)[1] for price in prices])
best_price, d_star = prices[d.argmax()], d.max()
gap = max(0.0, p_star - d_star)
path = dual_ascent(PRICE)

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(7.5, 10.5), layout="constrained")
top.axvspan(x[0], LEVEL, color="C2", alpha=0.1, label="feasible: x ≤ c")
top.plot(x, f(x), "k", label="objective f(x)")
top.plot(x, f(x) + PRICE * g(x), color="C0", label="Lagrangian f(x) + λ(x − c)")
top.plot(x_lag, d_price, "o", color="C0")
top.plot(x_best, p_star, "o", color="C7", label="constrained optimum, value p*")
top.set(title=f"{PROBLEM} problem at price λ = {PRICE:g}", xlabel="x", ylabel="cost",
        xlim=(x[0], x[-1]), ylim=(-0.5, 7))
top.legend(loc="upper center", bbox_to_anchor=(0.55, 1))

u = g(x)
middle.axvspan(u[0], 0, color="C2", alpha=0.1)
middle.plot(u, f(x), "k", label="achievable pairs (g(x), f(x))")
middle.plot(u, d_price - PRICE * u, color="C0", label="supporting line with slope −λ")
middle.plot(g(x_lag), f(x_lag), "o", color="C0")
middle.plot(0, d_price, "s", color="C0", label="its height at u = 0 is d(λ)")
middle.plot(g(x_best), p_star, "o", color="C7", label="p*")
middle.set(title="the same price as a line", xlabel="u = g(x)  (constraint value)", ylabel="cost f(x)",
           xlim=(u[0], u[-1]), ylim=(-0.5, 7))
middle.legend(loc="upper center", bbox_to_anchor=(0.55, 1))

bottom.axhline(p_star, color="C7", ls="--", label="primal optimum p*")
bottom.plot(prices, d, color="C0", label="dual function d(λ), always concave")
bottom.plot(path, [dual(price)[1] for price in path], ".-", color="C1", lw=0.8, ms=8,
            label=f"dual ascent from λ = {PRICE:g}")
bottom.plot(best_price, d_star, "*", color="C6", ms=13, label="best bound d*")
bottom.set(title=f"duality gap p* − d* = {gap:.3f}", xlabel="price λ", ylabel="lower bound d(λ)",
           ylim=(d.min() - 0.2, max(p_star, d_star) + 0.4))
bottom.legend(loc="lower center", ncols=2)

print(f"p* (primal optimum)        {p_star:.4f} at x = {x_best:.3f}")
print(f"{f'd({PRICE:g}), your price':<26} {d_price:.4f}, x_lambda = {x_lag:.3f}, violation {g(x_lag):+.3f}")
print(f"d* (best bound)            {d_star:.4f} at lambda = {best_price:.3f}")
print(f"duality gap p* - d*        {gap:.3f}")
prices_tried = [f"{price:.2f}" for price in path]
if len(prices_tried) > 13:
    prices_tried[9:-4] = ["..."]
print(f"{f'dual ascent, {len(path) - 1} steps':<26} {', '.join(prices_tried)}")
plt.show()
