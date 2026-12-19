"""Scaling laws: how to split a compute budget.

Uses the Chinchilla loss formula to find the model size and the amount of training
data that give the lowest loss for a fixed training budget.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
LOG10_COMPUTE = 23.5   # training budget: 10**23.5 FLOPs
SHOW_FIVE = True       # also show budgets 10 and 100 times smaller and larger
SHOW_MODELS = True

# fitted constants of Hoffmann et al. (2022), "approach 3"
E, A, B, ALPHA, BETA = 1.69, 406.4, 410.7, 0.34, 0.28

MODELS = {             # parameters N, training tokens D
    "GPT-3": (175e9, 300e9), "Gopher": (280e9, 300e9), "Chinchilla": (70e9, 1.4e12),
    "LLaMA-2 70B": (70e9, 2e12), "LLaMA-3 8B": (8e9, 15e12), "GPT-2 1.5B": (1.5e9, 10e9),
}
LABEL_TOP = {"GPT-3": (6, 8), "Gopher": (7, 0), "Chinchilla": (7, -2), "LLaMA-2 70B": (2, -13),
             # label offsets
              "LLaMA-3 8B": (-7, 2), "GPT-2 1.5B": (6, 4)}
LABEL_BOTTOM = {"GPT-3": (-7, -3), "LLaMA-2 70B": (6, 3), "Chinchilla": (6, -8)}


def loss(N, D):
    """Irreducible loss + penalty for a finite model + penalty for finite data."""
    return E + A / N**ALPHA + B / D**BETA


def optimum(C):
    """Best (N, D) for a budget C = 6 N D.

    Put D = C / (6 N) into the loss and set the derivative with respect to N to zero:
    alpha A / N**alpha = beta B / D**beta, so both penalties shrink at the same rate.
    """
    N = (ALPHA * A / (BETA * B) * (C / 6) ** BETA) ** (1 / (ALPHA + BETA))
    return N, C / (6 * N)


def short(v):
    for size, letter in [(1e12, "T"), (1e9, "B"), (1e6, "M")]:
        if v >= size:
            return f"{v / size:.1f}".removesuffix(".0") + letter
    return f"{v:.0f}"


# --- compute ------------------------------------------------------------
C = 10**LOG10_COMPUTE
N_best, D_best = optimum(C)
sizes = np.logspace(7, 13, 601)
by_search = sizes[loss(sizes, C / (6 * sizes)).argmin()]        # check: brute force over N
shifts = [-2, -1, 1, 2, 0] if SHOW_FIVE else [0]
frontier = np.array([optimum(c) for c in np.logspace(15, 29, 200)])

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 10), layout="constrained")
names = {0: f"budget C = $10^{{{LOG10_COMPUTE:g}}}$", 2: "10 and 100 times less or more"}
for shift in shifts:
    budget = C * 10.0**shift
    style = dict(color="C0", lw=2.6) if shift == 0 else dict(color="0.75", lw=1.4)
    top.plot(sizes, loss(sizes, budget / (6 * sizes)), **style,
              label=names.get(shift))
    bottom.plot(sizes, budget / (6 * sizes), "--", color="k" if shift == 0 else "0.45", lw=1.2,
               label="constant compute $6ND = C$" if shift == 0 else None)
top.plot(frontier[:, 0], loss(*frontier.T), "C1--", lw=1.4, label="best size for every budget")
top.plot(N_best, loss(N_best, D_best), "C1o", ms=9)
top.axhline(E, color="0.5", ls=":")
top.text(1.2e7, E + 0.01, "irreducible loss E", color="0.4", fontsize=8.5)
low, high = [loss(*optimum(C * 10.0**s)) for s in (max(shifts), min(shifts))]
top.set(xscale="log", title="a fixed budget has a best model size", xlabel="parameters N",
        ylabel="predicted loss",
         xlim=(1e7, 1e13), ylim=(max(E - 0.02, low - 0.15), high + 0.7))

tokens = np.logspace(9, 14, 300)
surface = loss(sizes[None, :], tokens[:, None])
bottom.contourf(sizes, tokens, surface, levels=np.linspace(1.8, 3.6, 19), cmap="Blues_r", extend="both",
                alpha=0.75)
lines = bottom.contour(sizes, tokens, surface, levels=[2.0, 2.2, 2.4, 2.7, 3.0, 3.5], colors="k",
                       linewidths=0.6, alpha=0.5)
bottom.clabel(lines, fontsize=7.5)
bottom.plot(*frontier.T, "C1", lw=2.4, label="compute-optimal")
bottom.plot(sizes, 20 * sizes, ":", color="C6", lw=2, label="D = 20 N")
bottom.plot(N_best, D_best, "C1o", ms=9)
bottom.set(xscale="log", yscale="log", title="loss for every model size and data size", xlabel="parameters N",
          ylabel="training tokens D", xlim=(1e7, 1e13), ylim=(1e9, 1e14))
bottom.grid(False)

if SHOW_MODELS:
    for name, (N, D) in MODELS.items():
        for ax, y, (dx, dy) in [(top, loss(N, D), LABEL_TOP[name]),
                                (bottom, D, LABEL_BOTTOM.get(name, (6, -3)))]:
            ax.plot(N, y, "C2o", ms=6)
            ax.annotate(name, (N, y), (dx, dy), textcoords="offset points", fontsize=8,
                        ha="left" if dx > 0 else "right")
top.legend(loc="upper right")
bottom.legend(loc="upper left", frameon=True)

print(f"budget C             10^{LOG10_COMPUTE:g} FLOPs")
print(f"optimal N*           {short(N_best)}   (brute-force search: {short(by_search)})")
print(f"optimal D*           {short(D_best)}")
print(f"tokens per parameter {D_best / N_best:.1f}")
print(f"predicted loss       {loss(N_best, D_best):.3f}")
print(f"N* grows like C^{BETA / (ALPHA + BETA):.2f}, D* like C^{ALPHA / (ALPHA + BETA):.2f}")
print("\nmodel          tokens/param   loss   best loss for the same budget (with N)")
for name, (N, D) in MODELS.items():
    best = optimum(6 * N * D)
    print(f"{name:<14} {D / N:>12.1f} {loss(N, D):>6.3f}   {loss(*best):.3f} ({short(best[0])})")
plt.show()
