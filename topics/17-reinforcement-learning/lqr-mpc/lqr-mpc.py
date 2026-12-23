"""LQR & MPC: balance a cart-pole that starts next to a wall.

LQR comes from iterating the Riccati equation on the linearised model; MPC re-solves a constrained quadratic
program over the next N steps at every step (force limit + soft walls, accelerated projected gradient).
Both control the true, nonlinear cart-pole.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
R_COST = 0.1        # force cost r (page: 0.01 ... 10)
HORIZON = 40        # MPC horizon in steps of 0.02 s
TERMINAL_P = True   # MPC final-state cost from Riccati (else Q)
U_MAX = 50.0        # force limit in N (50 = none)
THETA0 = 0.3        # start lean in rad (toward the right wall)
MASS_FACTOR = 1.0   # true pole mass / the model's (0.25, 0.5, 1, 2, 4)

G, MC, MP, LH, DT, STEPS = 9.81, 1.0, 0.1, 0.5, 0.02, 300
WALL, SAFE, X0, RHO = 1.0, 0.95, 0.5, 1e4
Q = np.diag([1, 0.1, 10, 0.1])


def dynamics(s, u, mp):
    """Frictionless cart-pole; theta = 0 is upright, theta > 0 leans toward +x."""
    _, v, th, w = s
    M, st, ct = MC + mp, np.sin(th), np.cos(th)
    tmp = (u + mp * LH * w * w * st) / M
    ath = (G * st - ct * tmp) / (LH * (4 / 3 - mp * ct * ct / M))
    return np.array([v, tmp - mp * LH * ath * ct / M, w, ath])


def rk4(s, u, mp):
    k1 = dynamics(s, u, mp); k2 = dynamics(s + DT / 2 * k1, u, mp)
    k3 = dynamics(s + DT / 2 * k2, u, mp); k4 = dynamics(s + DT * k3, u, mp)
    return s + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def linearise(mp=MP):
    """x_{t+1} = A x_t + B u_t around the upright pole (exact discretisation by power series)."""
    M = MC + mp
    a = LH * (4 / 3 - mp / M)
    Ac = np.zeros((4, 4)); Ac[0, 1] = Ac[2, 3] = 1
    Ac[3, 2], Ac[1, 2] = G / a, -mp * LH * G / (M * a)
    Bc = np.array([0, (1 + mp * LH / (M * a)) / M, 0, -1 / (M * a)])
    A, S, term = np.eye(4), np.eye(4) * DT, np.eye(4)
    for k in range(1, 14):
        term = term @ Ac * DT / k
        A, S = A + term, S + term * DT / (k + 1)
    return A, S @ Bc


def riccati(A, B, r):
    """Iterate P <- Q + A'PA - A'PB (r + B'PB)^-1 B'PA from P = Q until it stops changing."""
    P = Q.copy()
    for it in range(5000):
        K = (B @ P @ A) / (r + B @ P @ B)
        P_new = Q + A.T @ P @ A - np.outer(A.T @ P @ B, K)
        if np.abs(P_new - P).max() < 1e-10:
            return P_new, (B @ P_new @ A) / (r + B @ P_new @ B), it + 1
        P = P_new


class MPC:
    """Condensed QP in the N forces: min 1/2 U'HU + (F x)'U, |u| <= U_MAX, soft walls |x_k| <= SAFE."""

    def __init__(self, A, B, r, N, P_final):
        powers = [np.linalg.matrix_power(A, k) for k in range(N + 1)]
        Gam = np.zeros((N, 4, N))                      # state k+1 = A^(k+1) x0 + sum_j Gam[k][:, j] u_j
        for k in range(N):
            for j in range(k + 1):
                Gam[k, :, j] = powers[k - j] @ B
        W = [Q] * (N - 1) + [P_final]
        self.H = sum(Gam[k].T @ W[k] @ Gam[k] for k in range(N)) + r * np.eye(N)
        self.F = sum(Gam[k].T @ W[k] @ powers[k + 1] for k in range(N))
        self.Pp, self.Gp = np.array([powers[k + 1][0] for k in range(N)]), Gam[:, 0, :]
        self.lip = np.linalg.eigvalsh(self.H + RHO * self.Gp.T @ self.Gp).max()
        self.prev = np.zeros(N)

    def plan(self, x, iters=250):
        U = -np.linalg.solve(self.H, self.F @ x)       # unconstrained optimum (= LQR's plan with P_final = P)
        pos = lambda U: self.Pp @ x + self.Gp @ U
        if np.all(np.abs(U) <= U_MAX) and np.all(np.abs(pos(U)) <= SAFE):
            return U
        U = np.r_[self.prev[1:], 0.0]; Y, t = U.copy(), 1.0    # warm start: last plan shifted by one step
        for _ in range(iters):                         # FISTA: gradient step, clip to the force limit, momentum
            p = pos(Y)
            over = np.maximum(p - SAFE, 0) + np.minimum(p + SAFE, 0)
            grad = self.H @ Y + self.F @ x + RHO * self.Gp.T @ over
            U_new = np.clip(Y - grad / self.lip, -U_MAX, U_MAX)
            t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
            Y, U, t = U_new + (t - 1) / t_new * (U_new - U), U_new, t_new
        return U


def run(policy):
    s, xs, us, end = np.array([X0, 0, THETA0, 0.0]), [], [], None
    for t in range(STEPS):
        u = policy(s); xs.append(s); us.append(u)
        s = rk4(s, u, MP * MASS_FACTOR)
        if abs(s[0]) > WALL or abs(s[2]) > np.pi / 2:
            end = ("hit the wall" if abs(s[0]) > WALL else "pole fell", (t + 1) * DT); break
    xs.append(s)
    J = sum(x @ Q @ x + R_COST * u * u for x, u in zip(xs, us)) * DT
    return np.array(xs), np.array(us), J, end


A, B = linearise()
P, K, iters = riccati(A, B, R_COST)
mpc = MPC(A, B, R_COST, HORIZON, P if TERMINAL_P else Q)


def mpc_policy(s):
    mpc.prev = mpc.plan(s)
    return mpc.prev[0]


runs = {"LQR": run(lambda s: float(np.clip(-K @ s, -U_MAX, U_MAX))), "MPC": run(mpc_policy)}

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True, layout="constrained")
for (name, (xs, us, J, end)), c in zip(runs.items(), ["C0", "C1"]):
    t = np.arange(len(xs)) * DT
    ax[0].plot(t, xs[:, 0], c, label=name)
    ax[1].plot(t, np.degrees(xs[:, 2]), c)
    ax[2].plot(t[:-1], us, c)
    if end:
        ax[0].plot(end[1], xs[-1, 0], "x", color=c, ms=10)
for w in (-WALL, WALL):
    ax[0].axhline(w, color="C7", ls="--", lw=1)
if U_MAX < 50:
    for w in (-U_MAX, U_MAX):
        ax[2].axhline(w, color="C7", ls="--", lw=1)
ax[0].set(ylabel="cart x (m)", title=f"Cart-pole from x = {X0} m, lean {THETA0} rad (walls at ±{WALL} m)")
ax[1].set(ylabel="pole angle (°)")
ax[2].set(ylabel="force (N)", xlabel="time (s)")
ax[0].legend()

print(f"Riccati converged after {iters} steps; K = {np.round(K, 2)}")
for name, (xs, us, J, end) in runs.items():
    what = f"{end[0]} at {end[1]:.2f} s" if end else f"balanced 6 s, cost J = {J:.3f}"
    print(f"{name}: {what}; max force {np.abs(us).max():.1f} N; furthest right {xs[:, 0].max():.3f} m")
plt.show()
