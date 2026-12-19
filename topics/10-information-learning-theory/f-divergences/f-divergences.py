"""f-divergences & Jensen-Shannon: one family of distances.

Computes six divergences from one formula and fits a single bell curve to a
two-bump target with each of them, to show what each one considers a good fit.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
TARGET = "two"       # one, two, uneven (70 : 30)
START_MEAN = 3.5     # the fit starts here
START_SD = 0.8
STEPS = 900          # gradient-descent steps

x = np.linspace(-16, 16, 2401)
dx = x[1] - x[0]


def log_normal(m, s):
    return -((x - m) ** 2) / (2 * s**2) - np.log(s * np.sqrt(2 * np.pi))


log_p = {"one": log_normal(0, 1),
         "two": np.logaddexp(np.log(0.5) + log_normal(-2, 0.6), np.log(0.5) + log_normal(2, 0.6)),
         "uneven": np.logaddexp(np.log(0.7) + log_normal(-2, 0.6), np.log(0.3) + log_normal(2, 0.6))}[TARGET]


# q(x) * f(p/q), from log densities. Each f is shifted so that the penalty is never negative (same total).
def forward_kl(p, q, a, b):
    return (p * (a - b) - p + q) / np.log(2)


def reverse_kl(p, q, a, b):
    return forward_kl(q, p, b, a)


def jensen_shannon(p, q, a, b):
    m = np.logaddexp(a, b) - np.log(2)                      # the 50:50 mixture
    return (p * (a - m) + q * (b - m)) / (2 * np.log(2))


def hellinger(p, q, a, b):
    return 0.5 * (np.sqrt(p) - np.sqrt(q)) ** 2


def total_variation(p, q, a, b):
    return 0.5 * abs(p - q)


def chi_squared(p, q, a, b):
    return np.exp(np.minimum(2 * a - b, 300)) - 2 * p + q


DIVERGENCES = {"KL(P‖Q) forward": forward_kl, "KL(Q‖P) reverse": reverse_kl, "Jensen-Shannon": jensen_shannon,
               "squared Hellinger": hellinger, "total variation": total_variation, "Pearson χ²": chi_squared}


def divergence(penalty, mean, sd):
    log_q = log_normal(mean, sd)
    return penalty(np.exp(log_p), np.exp(log_q), log_p, log_q).sum() * dx


def fit(penalty, mean, sd, h=1e-3):
    """Plain gradient descent on (mean, log sd), with a limit on the step length."""
    rate = 0.08 if penalty in (forward_kl, reverse_kl) else 0.25
    log_sd = np.log(sd)

    def value(m, s):
        return divergence(penalty, m, np.exp(s))

    for _ in range(STEPS):
        g = np.array([value(mean + h, log_sd) - value(mean - h, log_sd),
                      value(mean, log_sd + h) - value(mean, log_sd - h)]) / (2 * h)
        size = np.hypot(*g)
        if size < 1e-4:
            break                                           # flat: nothing left to follow
        step = -g * min(rate, 0.12 / size)
        mean, log_sd = np.clip(mean + step[0], -8, 8), np.clip(log_sd + step[1], np.log(0.3), np.log(4))
    return mean, np.exp(log_sd)


# --- compute ------------------------------------------------------------
fits = {name: fit(f, START_MEAN, START_SD) for name, f in DIVERGENCES.items()}
means = np.linspace(-8, 8, 161)
slides = {name: [divergence(f, m, START_SD) for m in means] for name, f in DIVERGENCES.items()}
t = 2 ** np.linspace(-5, 5, 400)                            # penalty curves: p = t, q = 1
curves = {name: f(t, 1, np.log(t), 0) for name, f in DIVERGENCES.items()}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["fit", "fit"], ["curve", "slide"]], figsize=(9, 7.5), layout="constrained")
ax["fit"].fill_between(x, np.exp(log_p), color="k", alpha=0.12, label="P")
for i, name in enumerate(DIVERGENCES):
    color = f"C{[0, 1, 2, 3, 6, 7][i]}"
    # thinner on top: ties stay visible
    ax["fit"].plot(x, np.exp(log_normal(*fits[name])), color=color, lw=6 - i, label=name)
    ax["curve"].plot(t, curves[name], color=color)
    ax["slide"].plot(means, np.minimum(slides[name], 1e3), color=color)
ax["fit"].set(title=f"best single bell curve found from mean {START_MEAN}, sd {START_SD}", xlabel="x",
              ylabel="density",
              xlim=(-6, 6), ylim=(0, None))
ax["fit"].legend(ncols=2)
ax["curve"].set_xscale("log", base=2)
ax["curve"].set(title="penalty f for each ratio",
                xlabel="ratio p/q  (left: Q has too much, right: too little)", ylim=(0, 4))
ax["slide"].set(title=f"divergence as Q (sd {START_SD}) slides past P", xlabel="mean of Q", ylim=(0, 4))

print(f"{'':<19}{'at the start':>13}{'after the fit':>15}{'mean':>8}{'sd':>7}")
for name, f in DIVERGENCES.items():
    start, end = divergence(f, START_MEAN, START_SD), divergence(f, *fits[name])
    print(f"{name:<19}{start:>13.4g}{end:>15.4f}{fits[name][0]:>8.2f}{fits[name][1]:>7.2f}")
plt.show()
