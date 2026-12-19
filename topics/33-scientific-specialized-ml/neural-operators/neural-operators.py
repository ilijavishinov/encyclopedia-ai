"""Fourier neural operator: learn the map "starting wave -> wave at a later time".

A finite-difference solver makes 150 examples on 32 points. A small Fourier neural
operator learns from them and is then tested on finer grids and on unfamiliar waves.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
EQUATION = "burgers"      # burgers (waves steepen), heat (waves only fade)
WAVES_KEPT = 6            # K: the Fourier layer ignores faster waves
TRAIN_GRID = 32
SEED = 1
PAIRS, STEPS, CHANNELS, FINE = 150, 1200, 6, 128
WAVES_IN_TRAINING, VISCOSITY, TIME = 3, 0.02, 0.15


def random_waves(count, waves, rng):
    """Random mixtures of 1..waves sine waves on the fine grid; faster waves are weaker."""
    x, k = np.arange(FINE) / FINE, np.arange(1, waves + 1)[:, None]
    size = 0.83 / np.sqrt(1 + 0.25 * k[:, 0]**2)
    return (rng.normal(0, size, (count, waves)) @ np.cos(2 * np.pi * k * x)
            + rng.normal(0, size, (count, waves)) @ np.sin(2 * np.pi * k * x))


def solve(a):
    """The trusted solver: u_t = -(u^2/2)_x + viscosity * u_xx, in many small time steps."""
    dx = 1 / FINE
    steps = int(np.ceil(TIME / min(0.25 * dx**2 / VISCOSITY, 0.15 * dx)))
    h, u = TIME / steps, a.copy()

    def rate(u):
        left, right = np.roll(u, 1, -1), np.roll(u, -1, -1)
        transport = (right**2 - left**2) / (4 * dx) if EQUATION == "burgers" else 0
        return VISCOSITY * (right - 2 * u + left) / dx**2 - transport

    for _ in range(steps):
        u = u + h * rate(u + h / 2 * rate(u))
    return u


def waves_on_grid(n):
    k = np.arange(WAVES_KEPT + 1)[:, None]
    return np.exp(2j * np.pi * k * np.arange(n) / n)          # one row per wave number


def forward(p, a):
    """a: (batch, n) on ANY grid. Returns the output and what the backward pass needs."""
    n, E = a.shape[1], waves_on_grid(a.shape[1])
    double = np.where(np.arange(WAVES_KEPT + 1) == 0, 1, 2)   # real signals: +k and -k come in pairs
    v = p["lift"][:, None] * a[:, None, :] + p["lift_b"][:, None]
    cache = []
    for layer in "01":
        F = v @ E.conj().T / n                                # Fourier transform, K+1 waves only
        Z = np.einsum("ijk,bjk->bik", p["R" + layer], F) * double
        z = (Z @ E).real + np.einsum("ij,bjq->biq", p["W" + layer], v) + p["b" + layer][:, None]
        cache.append((v, F, np.tanh(z)))
        v = np.tanh(z)
    return np.einsum("i,biq->bq", p["out"], v) + p["out_b"], (a, E, double, cache)


def backward(p, d, saved):
    """Gradients by the chain rule; d = d loss / d output."""
    a, E, double, cache = saved
    n, g = a.shape[1], {}
    g["out"], g["out_b"] = np.einsum("bq,biq->i", d, cache[1][2]), d.sum()
    dv = p["out"][:, None] * d[:, None, :]
    for layer in "10":
        v, F, h = cache[int(layer)]
        e = dv * (1 - h**2)
        dZ = (e @ E.conj().T) * double
        g["b" + layer] = e.sum((0, 2))
        g["W" + layer] = np.einsum("biq,bjq->ij", e, v)
        g["R" + layer] = np.einsum("bik,bjk->ijk", dZ, F.conj())
        dF = np.einsum("ijk,bik->bjk", p["R" + layer].conj(), dZ)
        dv = (dF @ E).real / n + np.einsum("ij,biq->bjq", p["W" + layer], e)
    g["lift"], g["lift_b"] = np.einsum("biq,bq->i", dv, a), dv.sum((0, 2))
    return g


def relative_error(p, a, u):
    return np.mean(np.linalg.norm(forward(p, a)[0] - u, axis=1) / np.linalg.norm(u, axis=1))


# --- examples from the solver -------------------------------------------
rng = np.random.default_rng(SEED)
a_train = random_waves(PAIRS, WAVES_IN_TRAINING, rng)
u_train = solve(a_train)
tests = []
for waves in range(1, 9):
    a = random_waves(40, waves, rng)
    tests.append((a, solve(a)))

# --- train with Adam on the coarse grid ---------------------------------
C, skip = CHANNELS, FINE // TRAIN_GRID
shape = (C, C, WAVES_KEPT + 1)
p = {"lift": rng.normal(size=C), "lift_b": np.zeros(C), "out": rng.normal(0, 0.3, C), "out_b": 0.0}
for layer in "01":
    p["R" + layer] = rng.normal(0, 0.2, shape) + 1j * rng.normal(0, 0.2, shape)
    p["W" + layer], p["b" + layer] = rng.normal(0, 0.4, (C, C)), np.zeros(C)
m, s = {k: 0 for k in p}, {k: 0 for k in p}
for step in range(1, STEPS + 1):
    i = rng.integers(PAIRS, size=12)
    a, u = a_train[i, ::skip], u_train[i, ::skip]
    out, saved = forward(p, a)
    grad = backward(p, 2 * (out - u) / (u**2).sum(1, keepdims=True) / len(i), saved)
    for k in p:
        m[k] = 0.9 * m[k] + 0.1 * grad[k]
        s[k] = 0.999 * s[k] + 0.001 * np.abs(grad[k])**2
        p[k] = p[k] - 0.016 * (1 - 0.97 * step / STEPS) * m[k] / (1 - 0.9**step) / (
            np.sqrt(s[k] / (1 - 0.999**step)) + 1e-8)

# --- test ---------------------------------------------------------------
by_waves = [relative_error(p, a[:, ::skip], u[:, ::skip]) for a, u in tests]
a, u = tests[WAVES_IN_TRAINING - 1]
grids = [16, 32, 64, 128]
by_grid = [relative_error(p, a[:, ::FINE // n], u[:, ::FINE // n]) for n in grids]

# --- draw ---------------------------------------------------------------
x = np.arange(FINE) / FINE
fig, ax = plt.subplot_mosaic([["easy", "hard"], ["waves", "grid"]], figsize=(9, 6.5), layout="constrained")
for key, waves in [("easy", WAVES_IN_TRAINING), ("hard", 8)]:
    a1, u1 = tests[waves - 1][0][:1], tests[waves - 1][1][:1]
    ax[key].plot(x, a1[0], "--", color="0.6", label="input: wave at time 0")
    ax[key].plot(x, u1[0], color="C2", lw=5, alpha=0.4, label="true solution (solver)")
    ax[key].plot(x, forward(p, a1)[0][0], color="C0", label="neural operator, 128 points")
    ax[key].set(title=f"input with up to {waves} waves", xlabel="position x")
ax["easy"].legend()
ax["waves"].bar(range(1, 9), by_waves, color=["C0" if k <= WAVES_IN_TRAINING else "C1" for k in range(1, 9)])
ax["waves"].set(title="unfamiliar inputs (orange) go wrong", xlabel="waves in the test input", ylabel="relative error")
ax["grid"].bar([str(n) for n in grids], by_grid)
ax["grid"].set(title=f"trained on {TRAIN_GRID} points, tested on any grid", xlabel="points", ylabel="relative error")

print(f"learned numbers      {sum(np.size(v) * (2 if np.iscomplexobj(v) else 1) for v in p.values())}")
print("error by grid        " + "  ".join(f"{n}: {e:.1%}" for n, e in zip(grids, by_grid)))
print("error by waves       " + "  ".join(f"{k}: {e:.0%}" for k, e in enumerate(by_waves, 1)))
plt.show()
