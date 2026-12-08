"""Shared models for Practical 5 (Simultaneous / coupled linear differential equations).

All drone parameters are ILLUSTRATIVE example values representative of a small (~1.5 kg)
quadcopter and a 2212-class outrunner motor; they are not measurements of a real aircraft.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

G = 9.81

# ------------------------------------------------------------------ motor (electro-mechanical)
MOTOR = dict(R=0.20, L=0.50e-3, K=0.010, J=2.0e-5, b=1.0e-5, V=11.1)


def motor_AB(R, L, K, J, b, **_):
    """x = [i, omega];  L di/dt = -R i - K w + V ;  J dw/dt = K i - b w - tau_load."""
    A = np.array([[-R / L, -K / L], [K / J, -b / J]])
    B = np.array([[1.0 / L, 0.0], [0.0, -1.0 / J]])      # inputs u = [V, tau_load]
    return A, B


# ------------------------------------------------------------------ hand-calculation "scaled" motor
A_MOTOR_SCALED = np.array([[-10.0, -5.0], [4.0, -1.0]])
B_MOTOR_SCALED = np.array([10.0, 0.0])

# ------------------------------------------------------------------ longitudinal 2x2 (speed hold)
A_LONG2 = np.array([[-1.0, -10.0], [0.5, -3.0]])        # x = [u, theta]
A_LONG2_SIGNERR = np.array([[-1.0, -10.0], [-0.5, -3.0]])

# ------------------------------------------------------------------ longitudinal 3-state
LONG3 = dict(Xu=-0.30, wa=6.0, za=0.70, ku=0.05)


def long3_A(Xu, wa, za, ku, g=G):
    """x = [u (m/s), theta (rad), q (rad/s)]; theta positive nose-up.
    u' = Xu u - g theta ;  theta' = q ;  q' = wa^2 (ku u - theta) - 2 za wa q"""
    return np.array([[Xu, -g, 0.0], [0.0, 0.0, 1.0], [wa**2 * ku, -wa**2, -2 * za * wa]])


# ------------------------------------------------------------------ lateral roll-sway 2x2
LAT = dict(Yv=-0.30, tau=0.20, kv=0.10)


def lat_A(Yv, tau, kv, g=G):
    """x = [v (m/s), phi (rad)];  v' = Yv v + g phi ;  phi' = -(phi + kv v)/tau"""
    return np.array([[Yv, g], [-kv / tau, -1.0 / tau]])


# ------------------------------------------------------------------ altitude hold 2x2
ALT = dict(m=1.5, kp=6.0, kd=6.0)


def alt_A(m, kp, kd):
    return np.array([[0.0, 1.0], [-kp / m, -kd / m]])


def simulate(A, x0, tspan, B=None, u=None, n=1500, method="RK45"):
    """Integrate x' = A x + B u(t) with solve_ivp (tight tolerances)."""
    A = np.asarray(A, float)
    def f(t, x):
        dx = A @ x
        if B is not None:
            dx = dx + np.asarray(B, float) @ np.atleast_1d(u(t))
        return dx
    te = np.linspace(*tspan, n)
    s = solve_ivp(f, tspan, np.asarray(x0, float), t_eval=te, method=method,
                  rtol=1e-10, atol=1e-12)
    return s.t, s.y


def classify(A):
    A = np.asarray(A, float)
    T, D = np.trace(A), np.linalg.det(A)
    disc = T * T - 4 * D
    tol = 1e-12
    if abs(D) < tol:
        return "degenerate (det = 0)"
    if D < 0:
        return "saddle point (unstable)"
    if abs(T) < tol:
        return "centre (neutrally stable)"
    st = "stable" if T < 0 else "unstable"
    if abs(disc) < 1e-9:
        return f"{st} degenerate (improper) node"
    if disc > 0:
        return f"{st} node"
    return f"{st} spiral (focus)"
