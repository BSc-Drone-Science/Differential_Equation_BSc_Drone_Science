"""Shared models and solvers for Practical 3 (Simple Harmonic Motion).

Everything numerical that appears in the manual is computed from the functions here,
so the plots, the verification script and the notebook all use one source of truth.
"""
import numpy as np
from scipy.special import ellipk

G = 9.81  # m/s^2


# --------------------------------------------------------------------- analytic SHM
def amp_phase(x0, v0, w):
    """Amplitude A and phase phi (rad, in (-pi, pi]) of x = A cos(w t + phi)."""
    A = np.hypot(x0, v0 / w)
    phi = np.arctan2(-v0 / w, x0)
    return A, phi


def shm_exact(t, x0, v0, w):
    """Exact x, v, a of x'' + w^2 x = 0 with x(0)=x0, x'(0)=v0."""
    x = x0 * np.cos(w * t) + (v0 / w) * np.sin(w * t)
    v = -x0 * w * np.sin(w * t) + v0 * np.cos(w * t)
    a = -w**2 * x
    return x, v, a


# --------------------------------------------------------------------- numerical
def rk4(f, t0, y0, h, n):
    """Classical fixed-step RK4 for y' = f(t, y). Returns t (n+1,), Y (n+1, d)."""
    t = t0 + h * np.arange(n + 1)
    Y = np.zeros((n + 1, len(y0)))
    Y[0] = y0
    for i in range(n):
        ti, yi = t[i], Y[i]
        k1 = f(ti, yi)
        k2 = f(ti + h / 2, yi + h / 2 * k1)
        k3 = f(ti + h / 2, yi + h / 2 * k2)
        k4 = f(ti + h, yi + h * k3)
        Y[i + 1] = yi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, Y


def euler(f, t0, y0, h, n):
    t = t0 + h * np.arange(n + 1)
    Y = np.zeros((n + 1, len(y0)))
    Y[0] = y0
    for i in range(n):
        Y[i + 1] = Y[i] + h * f(t[i], Y[i])
    return t, Y


def shm_rhs(w):
    return lambda t, y: np.array([y[1], -w**2 * y[0]])


def pendulum_rhs(g, L):
    return lambda t, y: np.array([y[1], -(g / L) * np.sin(y[0])])


def rk4_amplification(z):
    """RK4 stability polynomial R(z)."""
    return 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24


# --------------------------------------------------------------------- pendulum
def pendulum_period_exact(L, theta0, g=G):
    """Exact period of the nonlinear pendulum released from rest at theta0 (rad)."""
    k = np.sin(theta0 / 2)
    return 4 * np.sqrt(L / g) * ellipk(k**2)  # scipy uses parameter m = k^2


def pendulum_period_series(L, theta0, g=G):
    T0 = 2 * np.pi * np.sqrt(L / g)
    return T0 * (1 + theta0**2 / 16 + 11 * theta0**4 / 3072)


# --------------------------------------------------------------------- drone models
GIMBAL = dict(m=0.50, k_ball=1250.0, n_balls=4, x0=2.0e-3, v0=0.30)
SLUNG = dict(L=2.0, theta0_deg=8.0, m=1.5)
# carbon-fibre arm: tube OD 16 mm, ID 14 mm, length 0.25 m, E = 70 GPa, rho = 1600 kg/m^3
ARM = dict(E=70e9, D=16e-3, d=14e-3, L=0.25, M=0.12, rho=1600.0)
ROTOR_BAND_RPM = (4800.0, 7200.0)
N_BLADES = 2


def arm_model(E, D, d, L, M, rho, include_arm_mass=False):
    I = np.pi / 64 * (D**4 - d**4)
    k = 3 * E * I / L**3
    m_arm = rho * np.pi / 4 * (D**2 - d**2) * L
    m_eff = M + (33 / 140) * m_arm if include_arm_mass else M
    w = np.sqrt(k / m_eff)
    return dict(I=I, EI=E * I, k=k, m_arm=m_arm, m_eff=m_eff, w=w, f=w / (2 * np.pi))
