"""Physics-informed neural network for a damped spring.

Two small networks see the same few measurements from the first 45% of the time.
One is also graded on how badly it breaks the spring's equation of motion.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
FREQUENCY = 20            # omega of the spring; try 50
DAMPING = 0.12            # true damping ratio zeta
MEASUREMENTS = 10
NOISE = 0.03
PHYSICS_WEIGHT = 1.0      # lambda in the loss
LEARN_DAMPING = False     # True: the damping is unknown and is trained too
SEED = 1
HIDDEN, COLLOCATION, STEPS, LAST_MEASURED = 32, 60, 6000, 0.45


def true_motion(t):
    wd = FREQUENCY * np.sqrt(1 - DAMPING**2)
    return np.exp(-DAMPING * FREQUENCY * t) * (np.cos(wd * t) + DAMPING * FREQUENCY / wd * np.sin(wd * t))


def network(p, t):
    """u(t) = c + sum a*tanh(w*t + b), with its exact first and second derivative."""
    a, w, b, c = p["a"], p["w"], p["b"], p["c"]
    h = np.tanh(np.outer(t, w) + b)
    slope = 1 - h**2
    u, du, ddu = h @ a + c, (slope * w) @ a, (-2 * h * slope * w**2) @ a
    return u, du, ddu, h


def gradient(p, t, h, gu, gd, ge):
    """Chain rule: gradient of sum(gu*u + gd*u' + ge*u'') for every weight."""
    a, w = p["a"], p["w"]
    s1, t = 1 - h**2, t[:, None]
    s2 = -2 * h * s1
    s3 = -2 * s1**2 + 4 * h**2 * s1
    gu_, gd_, ge_ = gu[:, None], gd[:, None], ge[:, None]
    inner = a * (gu_ * s1 + gd_ * w * s2 + ge_ * w**2 * s3)
    return {"a": (gu_ * h + gd_ * w * s1 + ge_ * w**2 * s2).sum(0), "b": inner.sum(0), "c": gu.sum(),
            "w": (inner * t + gd_ * a * s1 + 2 * ge_ * a * w * s2).sum(0)}


def residual(p, t, damping):
    u, du, ddu, h = network(p, t)
    return ddu / FREQUENCY**2 + 2 * damping * du / FREQUENCY + u, du, h


def train(use_physics, t_data, y_data, rng):
    w = rng.normal(0, 8, HIDDEN)
    p = {"a": rng.normal(0, HIDDEN**-0.5, HIDDEN), "w": w, "b": -w * rng.random(HIDDEN), "c": 0.0, "zeta": 0.0}
    m, v = {k: 0.0 for k in p}, {k: 0.0 for k in p}
    t_check = np.linspace(0, 1, COLLOCATION)
    for step in range(1, STEPS + 1):
        u, _, _, h = network(p, t_data)
        zero = np.zeros_like(u)
        grad = gradient(p, t_data, h, 2 * (u - y_data) / len(u), zero, zero)      # data term
        grad["zeta"] = 0.0
        if use_physics:                                                          # physics term
            zeta = p["zeta"] if LEARN_DAMPING else DAMPING
            r, du, h = residual(p, t_check, zeta)
            c = 2 * PHYSICS_WEIGHT * r / COLLOCATION
            extra = gradient(p, t_check, h, c, 2 * zeta * c / FREQUENCY, c / FREQUENCY**2)
            for k in extra:
                grad[k] = grad[k] + extra[k]
            if LEARN_DAMPING:
                grad["zeta"] = np.sum(c * 2 * du / FREQUENCY)
        rate = 0.01 * min(1, 1 - 0.95 * (2 * step / STEPS - 1))
        for k in p:                                                              # Adam
            m[k] = 0.9 * m[k] + 0.1 * grad[k]
            v[k] = 0.999 * v[k] + 0.001 * grad[k]**2
            p[k] = p[k] - rate * m[k] / (1 - 0.9**step) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
    return p


# --- compute ------------------------------------------------------------
rng = np.random.default_rng(SEED)
t_data = LAST_MEASURED * (np.arange(MEASUREMENTS) + 0.5) / MEASUREMENTS
y_data = true_motion(t_data) + rng.normal(0, NOISE, MEASUREMENTS)
start = rng.integers(1e9)                       # both networks start from the same weights
plain = train(False, t_data, y_data, np.random.default_rng(start))
pinn = train(True, t_data, y_data, np.random.default_rng(start))
t = np.linspace(0, 1, 301)
truth = true_motion(t)
zeta = pinn["zeta"] if LEARN_DAMPING else DAMPING

# --- draw ---------------------------------------------------------------
fig, (top, low) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, height_ratios=[3, 2], layout="constrained")
top.axvspan(0, LAST_MEASURED, color="0.9", zorder=0)
top.plot(t, truth, color="0.6", lw=5, alpha=0.6, label="true motion")
for p, color, name, z in [(plain, "C1", "plain network (data only)", DAMPING), (pinn, "C0", "PINN (data + physics)", zeta)]:
    top.plot(t, network(p, t)[0], color=color, label=name)
    low.semilogy(t, abs(residual(p, t, z)[0]) + 1e-6, color=color, label=name)
top.plot(t_data, y_data, "ko", label="measurements")
top.set(title="only the grey part was measured", ylabel="position u", ylim=(-1.6, 1.6))
top.legend(loc="upper right", ncols=2)
low.set(title="how badly each network breaks the law of motion", xlabel="time t", ylabel="|residual| / ω²",
        ylim=(1e-4, 1e2))

for name, p in [("plain network", plain), ("PINN", pinn)]:
    error = np.linalg.norm(network(p, t)[0] - truth) / np.linalg.norm(truth)
    print(f"{name:<15} error over the whole second {error:.1%}")
if LEARN_DAMPING:
    print(f"damping found   {pinn['zeta']:.3f}   true {DAMPING}")
plt.show()
