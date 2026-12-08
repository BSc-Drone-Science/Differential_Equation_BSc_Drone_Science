"""Shared model code for Practical 4 (Damped Oscillations).

All drone parameter values below are ILLUSTRATIVE EXAMPLE VALUES chosen for teaching;
they are representative of a small (about 1.5 kg) quadcopter but are not measured data
from any particular aircraft.
"""
import numpy as np

G = 9.81

# ---------------------------------------------------------------- example parameter sets
# UAV pitch axis: J*theta'' + c*theta' + k*theta = 0 (linearised, attitude loop closed)
PITCH = dict(J=0.030, k=1.08, theta0_deg=15.0, rate0=0.0, zetas=(0.2, 1.0, 2.0))
# landing-gear leg (one quarter of a 2.4 kg drone): m x'' + c x' + k x = 0
GEAR = dict(m=0.60, k=6000.0, v0=-1.5)          # touchdown at 1.5 m/s downward
# camera gimbal pitch axis with PD control: J theta'' + Kd theta' + Kp theta = 0
GIMBAL = dict(J=0.002, Kp=0.5, zeta=1 / np.sqrt(2))


def params(m, c, k):
    """Return (omega_n, zeta, regime) for m x'' + c x' + k x = 0."""
    wn = np.sqrt(k / m)
    zeta = c / (2.0 * np.sqrt(k * m))
    if np.isclose(zeta, 1.0, rtol=1e-12, atol=1e-12):
        reg = "critically damped"
    elif zeta < 1:
        reg = "undamped" if zeta == 0 else "underdamped"
    else:
        reg = "overdamped"
    return wn, zeta, reg


def c_for_zeta(m, k, zeta):
    return 2.0 * zeta * np.sqrt(k * m)


def exact(t, wn, zeta, x0, v0):
    """Closed-form solution of x'' + 2 zeta wn x' + wn^2 x = 0 with x(0)=x0, x'(0)=v0.
    Returns (x, v)."""
    t = np.asarray(t, dtype=float)
    if np.isclose(zeta, 1.0):
        B = v0 + wn * x0
        x = (x0 + B * t) * np.exp(-wn * t)
        v = (B - wn * (x0 + B * t)) * np.exp(-wn * t)
    elif zeta < 1:
        wd = wn * np.sqrt(1 - zeta**2)
        s = zeta * wn
        B = (v0 + s * x0) / wd
        e = np.exp(-s * t)
        x = e * (x0 * np.cos(wd * t) + B * np.sin(wd * t))
        v = e * ((-s * x0 + wd * B) * np.cos(wd * t) + (-s * B - wd * x0) * np.sin(wd * t))
    else:
        q = wn * np.sqrt(zeta**2 - 1)
        r1, r2 = -zeta * wn + q, -zeta * wn - q
        C1 = (v0 - r2 * x0) / (r1 - r2)
        C2 = (r1 * x0 - v0) / (r1 - r2)
        x = C1 * np.exp(r1 * t) + C2 * np.exp(r2 * t)
        v = C1 * r1 * np.exp(r1 * t) + C2 * r2 * np.exp(r2 * t)
    return x, v


def rhs(wn, zeta):
    return lambda t, y: np.array([y[1], -2 * zeta * wn * y[1] - wn**2 * y[0]])


def rk4(f, y0, t0, t1, h):
    n = int(round((t1 - t0) / h))
    t = t0 + h * np.arange(n + 1)
    y = np.zeros((n + 1, len(y0)))
    y[0] = y0
    for i in range(n):
        k1 = f(t[i], y[i])
        k2 = f(t[i] + h / 2, y[i] + h / 2 * k1)
        k3 = f(t[i] + h / 2, y[i] + h / 2 * k2)
        k4 = f(t[i] + h, y[i] + h * k3)
        y[i + 1] = y[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y


def roots(wn, zeta):
    return np.roots([1.0, 2 * zeta * wn, wn**2])


def log_decrement_to_zeta(delta):
    return delta / np.sqrt(4 * np.pi**2 + delta**2)


def zeta_to_log_decrement(zeta):
    return 2 * np.pi * zeta / np.sqrt(1 - zeta**2)


def overshoot(zeta):
    """Fractional first overshoot for a step (= first undershoot ratio for release from rest)."""
    return np.exp(-np.pi * zeta / np.sqrt(1 - zeta**2))


def settling_time(t, x, x_ref, band=0.02):
    """Last time |x| exceeds band*|x_ref| (numerical 2 % settling time)."""
    idx = np.where(np.abs(x) > band * abs(x_ref))[0]
    if len(idx) == 0:
        return 0.0
    i = idx[-1]
    if i + 1 >= len(t):
        return np.nan
    # linear interpolation of the crossing
    y0, y1 = abs(x[i]) - band * abs(x_ref), abs(x[i + 1]) - band * abs(x_ref)
    return t[i] + (t[i + 1] - t[i]) * y0 / (y0 - y1)


def settle_exact(wn, zeta, x0, v0, band=0.02, t_end=None, n=400001):
    if t_end is None:
        t_end = 12.0 / (wn * min(zeta, 1.0)) if zeta >= 1 else 12.0 / (zeta * wn)
        if zeta > 1:
            t_end = 12.0 / (wn * (zeta - np.sqrt(zeta**2 - 1)))
    t = np.linspace(0, t_end, n)
    x, _ = exact(t, wn, zeta, x0, v0)
    return settling_time(t, x, x0 if x0 != 0 else 1.0, band)


def energy(m, k, x, v):
    return 0.5 * m * v**2 + 0.5 * k * x**2
