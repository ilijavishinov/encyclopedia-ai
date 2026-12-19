"""Dirichlet process and Chinese restaurant process.

Customers join a table in proportion to its size, or open a new one in proportion to alpha.
The weights of the tables of an infinite restaurant come from breaking a stick again and again.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
ALPHA = 3.0          # concentration, 0.1 to 30: larger means more tables
CUSTOMERS = 1500     # the page starts with 60 and stops at 1500
SEED = 18
RESTAURANTS = 100    # extra runs that show how much the number of tables varies

rng = np.random.default_rng(SEED)


def restaurant():
    """Seat all customers one by one; returns the table of each customer."""
    seats, tables = [], 0
    for n, u in enumerate(rng.uniform(size=CUSTOMERS)):
        u *= n + ALPHA
        if u < n:                        # chance n / (n + alpha): sit down with a random earlier customer,
            seats.append(seats[int(u)])  # which picks table k with probability n_k / (n + alpha)
        else:                            # chance alpha / (n + alpha): open a new table
            seats.append(tables)
            tables += 1
    return np.array(seats)


def stick_breaking(pieces):
    """Weights of one random draw G ~ DP(alpha): each piece is a Beta(1, alpha) share of what is left."""
    share = rng.beta(1, ALPHA, pieces)
    left = np.r_[1, np.cumprod(1 - share)[:-1]]
    return share * left


# --- compute ------------------------------------------------------------
seats = restaurant()
sizes = np.sort(np.bincount(seats))[::-1]
occupied = np.maximum.accumulate(seats) + 1        # tables in use after each customer
runs = np.array([np.maximum.accumulate(restaurant()) + 1 for _ in range(RESTAURANTS)])
sticks = stick_breaking(40)

n = np.arange(1, CUSTOMERS + 1)
approximation = ALPHA * np.log(1 + n / ALPHA)
exact = np.cumsum(ALPHA / (ALPHA + n - 1))         # sum of the chances to open a table

# --- draw ---------------------------------------------------------------
fig, (top, middle, bottom) = plt.subplots(3, 1, figsize=(8.5, 8), height_ratios=[1.2, 1.3, 1],
                                          layout="constrained")
show = min(len(sizes), 60)
room = max(show, 10)
top.bar(np.arange(1, show + 1), sizes[:show], color="C0")
top.set(title=f"{CUSTOMERS} customers at {len(sizes)} tables", xlabel="table (by size)", ylabel="customers",
        xlim=(0.4, room + 0.6), xticks=np.arange(1, room + 1, room // 10))

low, high = np.percentile(runs, [10, 90], axis=0)
middle.fill_between(n, low, high, color="C1", alpha=0.2, lw=0,
                    label=f"middle 80% of {RESTAURANTS} other restaurants")
middle.plot(n, occupied, color="C1", lw=2, label="this restaurant")
middle.plot(n, approximation, color="k", ls="--", label="α log(1 + n/α)")
middle.set(title="the number of tables grows like a logarithm", xlabel="customers n",
           ylabel="occupied tables", xlim=(0, CUSTOMERS), ylim=(0, None))
middle.legend(loc="lower right")

bottom.bar(np.arange(1, 26), sticks[:25], color="C3")
bottom.set(title="stick-breaking: weights of one random draw G ~ DP(α)", xlabel="component k",
           ylabel="weight", xticks=[1, 5, 10, 15, 20, 25], xlim=(0.4, 25.6))

print(f"customers                    {CUSTOMERS}, α = {ALPHA:g}")
print(f"tables                       {len(sizes)}")
print(f"expected, α log(1 + n/α)     {approximation[-1]:.1f}")
print(f"expected, exact sum          {exact[-1]:.1f}")
print(f"average of {RESTAURANTS} restaurants   {runs[:, -1].mean():.1f}")
print(f"largest table                {sizes[0] / CUSTOMERS:.0%} of all customers")
print(f"next customer, new table     {ALPHA / (CUSTOMERS + ALPHA):.3f}")
print(f"stick: 3 largest weights     {np.sort(sticks)[::-1][:3].round(2)}")
plt.show()
