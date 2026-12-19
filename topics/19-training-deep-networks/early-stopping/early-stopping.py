"""Early stopping.

A model with more parameters than data points is trained by mini-batch gradient
descent. Held-out data decide when to stop; patience decides how long to wait.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
PATIENCE = 20        # epochs without improvement before stopping: 1 to 500
N_VALIDATION = 30    # validation points, 5 to 200
NOISE = 0.5          # standard deviation of the noise in y
GO_BACK = True       # restore the weights of the best epoch after stopping
SEED = 11

N_TRAIN, FEATURES, EPOCHS, BATCH, REPEATS = 30, 40, 2000, 3, 40
scale = (1 + np.arange(FEATURES) / 2) ** -1.1    # high frequencies get small features, so they are learned late
LEARNING_RATE = 0.5 / np.sum(scale**2)
rng = np.random.default_rng(SEED)


def true_curve(x):
    return np.sin(3 * x) + 0.8 * np.cos(12 * x)


def features(x):
    """40 cosine waves evaluated at each x (the last axis)."""
    return scale * np.cos(np.pi * np.arange(FEATURES) * (x[..., None] + 1) / 2)


def make_data(n):
    """One data set per row; row 0 is the one shown in detail."""
    x = rng.uniform(-1, 1, (REPEATS + 1, n))
    return x, true_curve(x) + NOISE * rng.normal(size=x.shape)


def train(x, y, x_val, y_val):
    """Mini-batch gradient descent on all data sets side by side. Returns errors and weights per epoch."""
    F, F_val, F_grid = features(x), features(x_val), features(grid)
    sets = np.arange(len(x))[:, None]
    w = np.zeros((len(x), FEATURES))
    errors, shown_weights = np.zeros((3, len(x), EPOCHS + 1)), np.zeros((EPOCHS + 1, FEATURES))
    for epoch in range(EPOCHS + 1):
        errors[0, :, epoch] = np.mean(((F @ w[..., None])[..., 0] - y)**2, axis=1)
        errors[1, :, epoch] = np.mean(((F_val @ w[..., None])[..., 0] - y_val)**2, axis=1)
        errors[2, :, epoch] = np.mean((w @ F_grid.T - true_curve(grid))**2, axis=1) + NOISE**2
        shown_weights[epoch] = w[0]
        order = rng.permuted(np.tile(np.arange(N_TRAIN), (len(x), 1)), axis=1)
        for batch in np.split(order, N_TRAIN // BATCH, axis=1):
            Fb = F[sets, batch]
            residual = (Fb @ w[..., None])[..., 0] - y[sets, batch]
            w = w - LEARNING_RATE * (residual[:, None] @ Fb)[:, 0] / BATCH
    return errors, shown_weights


def early_stop(validation, patience):
    """The whole method: remember the best epoch, stop when it is `patience` epochs old."""
    best = 0
    for epoch, error in enumerate(validation):
        if error < validation[best]:
            best = epoch
        elif epoch - best >= patience:
            return best, epoch
    return best, len(validation) - 1


# --- compute ------------------------------------------------------------
grid = np.linspace(-1, 1, 161)
(x, y), (x_val, y_val) = make_data(N_TRAIN), make_data(N_VALIDATION)
(training, validation, new_data), weights = train(x, y, x_val, y_val)
best, stop = early_stop(validation[0], PATIENCE)
keep = best if GO_BACK else stop

patiences = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500]
average = []
for p in patiences:
    stops = [early_stop(v, p) for v in validation[1:]]
    average.append(np.mean([e[s[0] if GO_BACK else s[1]] for e, s in zip(new_data[1:], stops)]))

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["curves", "curves"], ["fit", "patience"]], figsize=(9, 7.5), layout="constrained")
epochs = np.arange(EPOCHS + 1) + 1        # +1 so that epoch 0 fits on the log axis
for curve, color, name in [(training, "C0", "training"), (validation, "C1", "validation"),
                           (new_data, "C2", "unlimited new data")]:
    ax["curves"].semilogx(epochs, curve[0], color=color, label=name)
ax["curves"].axvspan(best + 1, stop + 1, color="C3", alpha=0.25, label="waiting time (patience)")
ax["curves"].axvspan(stop + 1, EPOCHS + 1, color="k", alpha=0.08, label="never trained")
ax["curves"].plot(best + 1, validation[0, best], "o", color="C1")
ax["curves"].set(title=f"best epoch {best}, stopped at {stop}", xlabel="epoch + 1", ylabel="mean squared error",
                 xlim=(1, EPOCHS + 1), ylim=(0, None))
ax["curves"].legend(ncols=2)

ax["fit"].plot(grid, true_curve(grid), "--", color="C2", label="true curve")
ax["fit"].plot(grid, features(grid) @ weights[-1], color="0.7", lw=1, label=f"after {EPOCHS:,} epochs")
ax["fit"].plot(grid, features(grid) @ weights[keep], color="C6", lw=2, label=f"model you keep (epoch {keep})")
ax["fit"].plot(x[0], y[0], "o", ms=5, color="C0")
ax["fit"].set(title="the fitted curve", xlabel="x", ylabel="y", ylim=(-2.6, 2.8))
ax["fit"].legend(loc="upper left", fontsize=7.5)

ax["patience"].semilogx(patiences, average, "o-", color="C6", label="early stopping")
ax["patience"].axhline(new_data[1:, -1].mean(), ls="--", color="C0", label=f"train all {EPOCHS:,} epochs")
ax["patience"].axhline(new_data[1:].min(1).mean(), ls="--", color="C2", label="best epoch, if we could see it")
ax["patience"].set(title=f"average of {REPEATS} data sets", xlabel="patience (epochs)", ylabel="error on new data")
ax["patience"].legend(fontsize=7.5)

print(f"best validation epoch      {best}, stopped at {stop}")
print(f"error on new data          {new_data[0, keep]:.3f} for the model you keep")
print(f"                           {new_data[0].min():.3f} best possible, {new_data[0, -1]:.3f} after all epochs")
print("average by patience        " + ", ".join(f"{p}: {a:.2f}" for p, a in zip(patiences, average)))
print(f"average without stopping   {new_data[1:, -1].mean():.2f}")
plt.show()
