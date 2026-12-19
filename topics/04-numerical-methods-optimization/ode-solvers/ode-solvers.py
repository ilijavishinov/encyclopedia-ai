"""ODE solvers: Euler, Runge-Kutta, implicit and symplectic steps.

Integrates an oscillator or a stiff decay with several one-step methods and
measures how the error depends on the step size.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PROBLEM = "oscillator"  # oscillator, stiff
H = 0.1                 # step size (0.001 to 1)
STIFFNESS = 100.0       # lambda, only used by the stiff problem (1 to 1000)

# Both problems are linear: y' = A*y + forcing(t). The oscillator q'' = -q has two
# numbers, position q and momentum p = q'. Stored as ONE complex number y = q + i*p,
# the pair of equations q' = p, p' = -q becomes simply y' = -i*y.
if PROBLEM == "oscillator":
    A, START, T_END = -1j, 1 + 0j, 20 * np.pi           # 10 periods
    forcing = lambda t: 0.0
    exact = lambda t: np.exp(-1j * t)                   # q = cos t, p = -sin t
else:                                                   # y' = -lambda * (y - cos t), y(0) = 0
    A, START, T_END = -STIFFNESS, 0.0, 6.0
    forcing = lambda t: STIFFNESS * np.cos(t)
    exact = lambda t: ((STIFFNESS**2 * (np.cos(t) - np.exp(-STIFFNESS * t)) + STIFFNESS * np.sin(t))
                       / (1 + STIFFNESS**2))


def slope(t, y):
    return A * y + forcing(t)


def euler(t, y, h):
    """Follow the slope at the start of the step."""
    return y + h * slope(t, y)


def implicit_euler(t, y, h):
    """Use the slope at the END: solve new = y + h*slope(t+h, new). Easy here because slope is linear in y."""
    return (y + h * forcing(t + h)) / (1 - h * A)


def rk4(t, y, h):
    """Average four trial slopes with weights 1-2-2-1."""
    k1 = slope(t, y)
    k2 = slope(t + h / 2, y + h / 2 * k1)
    k3 = slope(t + h / 2, y + h / 2 * k2)
    k4 = slope(t + h, y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def leapfrog(t, y, h):
    """Half kick of the momentum, full drift of the position, half kick (force = -q)."""
    q, p = y.real, y.imag
    p -= h / 2 * q
    q += h * p
    p -= h / 2 * q
    return complex(q, p)


METHODS = {"explicit Euler": (euler, "C7"), "implicit Euler": (implicit_euler, "C6"), "RK4": (rk4, "C0")}
if PROBLEM == "oscillator":
    METHODS["leapfrog (symplectic)"] = (leapfrog, "C2")


def integrate(step, h):
    """Take steps of (almost) h until T_END. Returns times and states; stops early when it blows up."""
    n = max(1, int(T_END / h + 0.5))
    h = T_END / n
    y, path = START, [START]
    for i in range(n):
        y = step(i * h, y, h)
        if PROBLEM == "stiff" and abs(y) > 1e6:
            return h * np.arange(len(path)), np.array(path), True
        path.append(y)
    return h * np.arange(n + 1), np.array(path), False


def error(step, h):
    """Oscillator: distance to the exact state at the end. Stiff: largest error on the way."""
    t, y, exploded = integrate(step, h)
    gap = abs(y - exact(t))
    return np.inf if exploded else gap[-1] if PROBLEM == "oscillator" else gap.max()


# --- compute ------------------------------------------------------------
runs = {name: integrate(step, H) for name, (step, _) in METHODS.items()}
step_sizes = np.logspace(-3, 0, 25)
errors = {name: np.array([error(step, h) for h in step_sizes]) for name, (step, _) in METHODS.items()}

# --- draw ---------------------------------------------------------------
fig, (path_ax, error_ax) = plt.subplots(1, 2, figsize=(10.5, 5), layout="constrained")
fine = np.linspace(0, 2 * np.pi if PROBLEM == "oscillator" else T_END, 1000)
for name, (t, y, exploded) in runs.items():
    color = METHODS[name][1]
    horizontal, vertical = (y.real, y.imag) if PROBLEM == "oscillator" else (t, y)
    path_ax.plot(horizontal, vertical, color=color, label=name + (" (exploded)" if exploded else ""))
    path_ax.plot(horizontal[-1], vertical[-1], "o", color=color, ms=6)
if PROBLEM == "oscillator":
    path_ax.plot(np.cos(fine), np.sin(fine), "k--", lw=1, label="exact orbit")
    path_ax.set(xlim=(-1.7, 1.7), ylim=(-1.7, 1.7), aspect="equal", xlabel="position q", ylabel="momentum p")
else:
    path_ax.plot(fine, exact(fine), "k--", lw=1, label="exact solution")
    path_ax.set(xlim=(0, T_END), ylim=(-1.6, 2.4), xlabel="time t", ylabel="y(t)")
path_ax.set_title(f"solution with step size h = {H:g}")

for name, e in errors.items():
    error_ax.loglog(step_sizes, np.clip(e, 1e-12, 1e2), color=METHODS[name][1])
error_ax.axvline(H, color="k", ls=":", lw=1.2, label="current h")
if PROBLEM == "stiff":
    error_ax.axvline(2 / STIFFNESS, color="C7", ls="--", lw=1, label="Euler stability limit 2/λ")
error_ax.set(title="error against step size" + (" (top edge = exploded)" if PROBLEM == "stiff" else ""),
             xlabel="step size h", ylabel="error at the end" if PROBLEM == "oscillator" else "largest error",
             ylim=(1e-12, 1.5e2), xlim=(1e-3, 1))
handles = [h for a in (path_ax, error_ax) for h in a.get_legend_handles_labels()[0]]
fig.legend(handles=handles, loc="outside lower center", ncols=4)

print(f"{PROBLEM}, h = {H:g}, {int(T_END / H + 0.5)} steps")
for name, (step, _) in METHODS.items():
    _, y, exploded = runs[name]
    if PROBLEM == "oscillator":
        print(f"{name:<22} final / initial energy {abs(y[-1])**2:<12.6g} final error {error(step, H):.3g}")
    else:
        print(f"{name:<22} " + ("blew up" if exploded else f"max error {error(step, H):.3g}"))
if PROBLEM == "stiff":
    print(f"h * lambda = {H * STIFFNESS:g} (Euler needs < 2, RK4 < 2.785)")
plt.show()
