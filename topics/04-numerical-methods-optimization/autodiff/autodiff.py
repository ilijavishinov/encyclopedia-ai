"""Automatic differentiation: forward and reverse mode.

Records the elementary steps of f(x1, x2) = ln x1 + x1 x2 - sin x2, pushes
derivatives through them in both directions, and compares with finite differences.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
MODE = "reverse"   # reverse (whole gradient), forward x1, forward x2 (one derivative per pass)
X1 = 2.0           # 0.5 to 4
X2 = 5.0           # -3 to 6
LOG10_H = -8.0     # finite-difference step h = 10 ** LOG10_H

tape = []          # every value ever computed, in order


class Var:
    """A number that remembers which values it was computed from, and the local derivatives."""

    def __init__(self, name, value, parents=()):
        self.name, self.value, self.parents = name, value, parents   # parents: (Var, d self / d parent)
        self.tangent = self.adjoint = 0.0
        tape.append(self)


def log(name, a):
    return Var(name, np.log(a.value), [(a, 1 / a.value)])


def sin(name, a):
    return Var(name, np.sin(a.value), [(a, np.cos(a.value))])


def add(name, a, b):
    return Var(name, a.value + b.value, [(a, 1.0), (b, 1.0)])


def subtract(name, a, b):
    return Var(name, a.value - b.value, [(a, 1.0), (b, -1.0)])


def multiply(name, a, b):
    return Var(name, a.value * b.value, [(a, b.value), (b, a.value)])


def forward_mode(seed):
    """Nudge one input by 1 and carry the effect along, in the order of the computation."""
    for v in tape:
        v.tangent = float(v is seed) + sum(local * parent.tangent for parent, local in v.parents)
    return tape[-1].tangent


def reverse_mode():
    """Start from d y / d y = 1 and hand each value's sensitivity back to its parents."""
    for v in tape:
        v.adjoint = 0.0
    tape[-1].adjoint = 1.0
    for v in reversed(tape):
        for parent, local in v.parents:
            parent.adjoint += local * v.adjoint      # += because a value can have several children


def f(x1, x2):
    return np.log(x1) + x1 * x2 - np.sin(x2)


# --- compute ------------------------------------------------------------
x1, x2 = Var("$x_1$", X1), Var("$x_2$", X2)
v1 = log("$v_1 = \\ln x_1$", x1)
v2 = multiply("$v_2 = x_1 x_2$", x1, x2)
v3 = sin("$v_3 = \\sin x_2$", x2)
v4 = add("$v_4 = v_1 + v_2$", v1, v2)
y = subtract("$y = v_4 - v_3$", v4, v3)

one_at_a_time = [forward_mode(x1), forward_mode(x2)]            # two passes for two inputs
reverse_mode()                                                  # one pass for all inputs
gradient = [x1.adjoint, x2.adjoint]
if MODE != "reverse":
    forward_mode(x1 if MODE == "forward x1" else x2)

h = np.logspace(-15, -1, 281)
slope, scale = gradient[0], abs(gradient[0]) or 1.0             # absolute errors if the slope is 0
forward_difference = lambda h: (f(X1 + h, X2) - f(X1, X2)) / h
central_difference = lambda h: (f(X1 + h, X2) - f(X1 - h, X2)) / (2 * h)
model = (h / 2 / X1**2 + 2.2e-16 * abs(f(X1, X2)) / h) / scale          # truncation + rounding

# --- draw ---------------------------------------------------------------
fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8), height_ratios=[1.3, 1], layout="constrained")
positions = {x1: (0, 3.4), x2: (0, 0.8), v1: (3, 4.2), v2: (3, 2.1), v3: (3, 0), v4: (6, 3.2), y: (9, 1.7)}
symbol, color = ("\\bar v", "C1") if MODE == "reverse" else ("\\dot v", "C0")
for v, (px, py) in positions.items():
    for parent, local in v.parents:
        qx, qy = positions[parent]
        ends = (px - 0.85, py), (qx + 0.85, qy)
        start, stop = ends if MODE == "reverse" else ends[::-1]     # arrows follow the derivatives
        top.annotate("", stop, start, arrowprops=dict(arrowstyle="->", color="0.55"))
        top.text((px + qx) / 2, (py + qy) / 2, f"$\\partial$ = {local:.3f}", ha="center", va="center",
                 fontsize=8.5, color="0.35", bbox=dict(facecolor="white", edgecolor="none", pad=1))
    top.text(px, py, f"{v.name}\nvalue {v.value:.4f}", ha="center", va="bottom", fontsize=9.5)
    derivative = v.adjoint if MODE == "reverse" else v.tangent
    top.text(px, py, f"${symbol}$ = {derivative:.4f}", ha="center", va="top", fontsize=10, color=color,
             weight="bold")
meaning = "adjoints $\\bar v = \\partial y/\\partial v$, right to left" if MODE == "reverse" else \
    f"tangents $\\dot v$ = change per unit of {'$x_1$' if MODE == 'forward x1' else '$x_2$'}, left to right"
top.set(title=f"{MODE}: {meaning}", xlim=(-1, 10), ylim=(-0.7, 5.1))
top.axis("off")

bottom.loglog(h, model, "--", color="0.6", label="model: $h|f''|/2 + \\varepsilon|f|/h$")
for rule, name, c in [(forward_difference, "forward difference", "C3"),
                      (central_difference, "central difference", "C2")]:
    bottom.loglog(h, abs(rule(h) - slope) / scale + 1e-17, color=c, label=name)
bottom.axhline(2.2e-16, color="C1", ls=":", lw=1.8, label="automatic differentiation: rounding only")
bottom.axvline(10**LOG10_H, color="k", ls=":", lw=1, label=f"your h = 1e{LOG10_H:g}")
bottom.set(title="finite differences: relative error of $\\partial f/\\partial x_1$", xlabel="step h",
           ylabel="relative error", ylim=(1e-17, 10))
bottom.legend(loc="upper center", ncols=2, frameon=True, framealpha=1, edgecolor="none")

print(f"f({X1:g}, {X2:g}) = {y.value:.6f}")
print(f"reverse mode, 1 pass      df/dx1 = {gradient[0]:.8f}   df/dx2 = {gradient[1]:.8f}")
print(f"forward mode, 2 passes    df/dx1 = {one_at_a_time[0]:.8f}   df/dx2 = {one_at_a_time[1]:.8f}")
print(f"by hand                   df/dx1 = {1 / X1 + X2:.8f}   df/dx2 = {X1 - np.cos(X2):.8f}")
print("finite differences for df/dx1 (relative error):")
for step in [10**LOG10_H, 1e-13, 1e-5, 1e-2]:
    forward, central = forward_difference(step), central_difference(step)
    print(f"  h = {step:.0e}   forward {forward:.8f} ({abs(forward - slope) / scale:.0e})"
          f"   central {central:.8f} ({abs(central - slope) / scale:.0e})")
plt.show()
