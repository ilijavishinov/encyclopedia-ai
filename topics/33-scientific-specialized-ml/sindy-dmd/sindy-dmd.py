"""SINDy (sparse regression on a library of candidate terms, with an optional weak form) and time-delay DMD.

The same three systems, knobs and steps as the page. The noise comes from NumPy's generator, not the page's,
so individual numbers differ a little from the lab while the behaviour is the same. Change SEED for a new
noise draw: with the degree-3 library on Lotka-Volterra one draw in three or four keeps extra terms (degree 2 is
right on every draw), just as with "New noise draw" on the page.
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
SYSTEM = "lv"        # "lv" Lotka-Volterra, "pend" damped pendulum, "lorenz"
NOISE = 0.01         # noise sd as a fraction of each variable's spread (0 ... 0.1)
DT = 0.02            # sampling interval (0.005 ... 0.1)
LIBRARY = "p3"       # "p2", "p3" polynomials up to degree 2 or 3, "p3t" degree 3 + sin, cos
LAM = None           # threshold; None = the page's default for the system
WEAK = False         # weak form instead of finite differences
RANK = 7             # DMD rank r
DELAYS = 30
SEED = 0           # noise draw

SYSTEMS = {
    "lv": dict(vars=["x", "y"], x0=[1.2, 1.2], T=30, win=2, lam=0.1, span=8,
               f=lambda s: np.array([2 / 3 * s[0] - 4 / 3 * s[0] * s[1], s[0] * s[1] - s[1]])),
    "pend": dict(vars=["th", "om"], x0=[2.5, 0.0], T=20, win=1, lam=0.1, span=3,
                 f=lambda s: np.array([s[1], -4 * np.sin(s[0]) - 0.2 * s[1]])),
    "lorenz": dict(vars=["x", "y", "z"], x0=[-8.0, 8.0, 27.0], T=20, win=0.3, lam=0.2, span=1,
                   f=lambda s: np.array([10 * (s[1] - s[0]), s[0] * (28 - s[2]) - s[1], s[0] * s[1] - 8 / 3 * s[2]])),
}


def simulate(f, x0, T, dt, sub):
    """Classical Runge-Kutta with `sub` substeps per sample; stops if the state blows up."""
    h, x, out = dt / sub, np.array(x0, float), [np.array(x0, float)]
    for _ in range(int(round(T / dt))):
        for _ in range(sub):
            a = f(x); b = f(x + h / 2 * a); c = f(x + h / 2 * b); d = f(x + h * c)
            x = x + h / 6 * (a + 2 * b + 2 * c + d)
        if not np.all(np.abs(x) < 1e4):
            break
        out.append(x.copy())
    return np.array(out)


def library(names, kind):
    """Candidate terms as (name, function of the state matrix X with one row per sample)."""
    terms = [("1", lambda X: np.ones(len(X)))]
    for deg in range(1, 3 if kind == "p2" else 4):
        for combo in itertools.combinations_with_replacement(range(len(names)), deg):
            terms.append(("".join(names[k] for k in combo), lambda X, c=combo: np.prod(X[:, list(c)], axis=1)))
    if kind == "p3t":
        for k, nm in enumerate(names):
            terms += [(f"sin {nm}", lambda X, k=k: np.sin(X[:, k])), (f"cos {nm}", lambda X, k=k: np.cos(X[:, k]))]
    return terms


def regression_rows(X, dt, terms, weak, win, n_windows=200, power=4):
    Theta = np.column_stack([fn(X) for _, fn in terms])
    if not weak:
        return Theta, np.gradient(X, dt, axis=0)           # central differences, one-sided at the ends
    H = max(6, round(win / dt)); s = np.arange(H + 1) / H
    w = np.full(H + 1, dt); w[[0, -1]] = dt / 2              # trapezoid weights
    phi = (s * (1 - s)) ** power
    dphi = power * (s * (1 - s)) ** (power - 1) * (1 - 2 * s) / (H * dt)
    starts = np.round(np.linspace(0, len(X) - 1 - H, min(n_windows, len(X) - H))).astype(int)
    G = np.array([(phi * w) @ Theta[a:a + H + 1] for a in starts])      # integral of phi * term
    b = np.array([-(dphi * w) @ X[a:a + H + 1] for a in starts])        # integral of phi * dx/dt, by parts
    return G, b


def stlsq(A, y, lam, rounds=10):
    """Sequentially thresholded least squares on columns scaled to unit RMS."""
    scale = np.sqrt((A ** 2).mean(0)); scale[scale == 0] = 1
    active = np.ones(A.shape[1], bool); xi = np.zeros(A.shape[1])
    for _ in range(rounds):
        xi = np.zeros(A.shape[1])
        xi[active] = np.linalg.lstsq(A[:, active] / scale[active], y, rcond=None)[0] / scale[active]
        keep = np.abs(xi) >= lam
        if keep.sum() == active.sum():
            break
        active = keep
    return np.where(active, xi, 0.0)


def dmd(X, dt, h, r, span):
    """Time-delay (Hankel) DMD: delayed copies spread over `span` time units, rank-r linear step map."""
    st = max(1, round(span / (h * dt)))
    Xc = X - X.mean(0)
    N = len(X) - (h - 1) * st - 1
    Z = np.column_stack([Xc[t:t + (h - 1) * st + 1:st].ravel() for t in range(N + 1)])
    U, sv, Vt = np.linalg.svd(Z[:, :-1], full_matrices=False)
    Ur, Sr, Vr = U[:, :r], sv[:r], Vt[:r].T
    A_tilde = Ur.T @ Z[:, 1:] @ Vr / Sr
    mu = np.linalg.eigvals(A_tilde)
    return mu, np.log(mu.astype(complex)) / dt, sv


S = SYSTEMS[SYSTEM]
lam = S["lam"] if LAM is None else LAM
rng = np.random.default_rng(SEED)
truth = simulate(S["f"], S["x0"], S["T"], DT, max(1, round(DT / 0.001)))
spread = truth.std(0)
X = truth + NOISE * spread * rng.standard_normal(truth.shape)
terms = library(S["vars"], LIBRARY)
A, Y = regression_rows(X, DT, terms, WEAK, S["win"])
Xi = np.column_stack([stlsq(A, Y[:, k], lam) for k in range(len(S["vars"]))])
model = lambda s: np.array([sum(c * fn(s[None])[0] for (_, fn), c in zip(terms, Xi[:, k]) if c) for k in range(Xi.shape[1])])
sim = simulate(model, S["x0"], S["T"], DT, max(2, round(DT / 0.002)))
far = np.abs(sim - truth[:len(sim)]) > 0.2 * spread
track = DT * np.argmax(far.any(1)) if far.any() else (DT * len(sim) if len(sim) < len(truth) else None)
mu, om, sv = dmd(X, DT, DELAYS, RANK, S["span"])

print(f"{SYSTEM}: noise {NOISE:.0%}, dt {DT}, library {LIBRARY} ({len(terms)} terms), lambda {lam}, "
      f"{'weak form' if WEAK else 'finite differences'}")
for k, v in enumerate(S["vars"]):
    rhs = " ".join(f"{c:+.3f} {nm}" for (nm, _), c in zip(terms, Xi[:, k]) if c)
    print(f"  d{v}/dt = {rhs or '0'}")
print(f"  {np.count_nonzero(Xi)} non-zero coefficients; model tracks the data "
      + ("for the whole run" if track is None else f"until t = {track:.2f}"))
up = sorted((o for o in om if o.imag > 1e-6), key=lambda o: o.imag)
print("  DMD frequencies (growth rate, frequency):", ", ".join(f"({o.real:.3f}, {o.imag:.3f})" for o in up))

# --- draw ---------------------------------------------------------------
fig, axs = plt.subplot_mosaic([["top", "top"], ["sv", "eig"]], figsize=(10, 7.5), layout="constrained")
ax0, ax1, ax2 = axs["top"], axs["sv"], axs["eig"]
t = np.arange(len(X)) * DT
for k, v in enumerate(S["vars"][:2]):
    ax0.plot(t, X[:, k], ".", ms=2, alpha=0.4, color=f"C{k}")
    ax0.plot(t[:len(sim)], sim[:, k], color=f"C{k}", label=f"{v}: data (dots), recovered model (line)")
ax0.set(xlabel="time", title=f"SINDy on {SYSTEM}: {np.count_nonzero(Xi)} terms kept")
ax0.legend(fontsize=8)
ax1.semilogy(np.arange(1, 21), sv[:20] / sv[0], "o", color="0.7", label="dropped")
ax1.semilogy(np.arange(1, RANK + 1), sv[:RANK] / sv[0], "o", color="C0", label=f"kept (r = {RANK})")
ax1.legend(fontsize=8)
ax1.axvline(RANK + 0.5, color="0.5", ls="--")
ax1.set(xlabel="singular value k", ylabel="sigma_k / sigma_1", title="Hankel singular values")
ax2.scatter(np.clip(om.real, -1.5, None), om.imag, color="C0")
ax2.axvline(0, color="0.5", lw=1)
ax2.set(xlim=(-1.55, 0.25), ylim=(0, None), xlabel="growth rate Re omega", ylabel="frequency Im omega",
        title="DMD eigenvalues, omega = ln(mu) / dt")
plt.show()
