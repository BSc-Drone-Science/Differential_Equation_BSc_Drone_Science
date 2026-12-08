"""Shared numerics for Practical 2 (Euler, Heun/RK2, RK4) and the UAV models."""
import numpy as np

G = 9.81

def euler_step(f, t, y, h):
    return y + h * f(t, y)

def heun_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h, y + h * k1)
    return y + h / 2 * (k1 + k2)

def rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h / 2, y + h / 2 * k1)
    k3 = f(t + h / 2, y + h / 2 * k2)
    k4 = f(t + h, y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

STEPPERS = {"Euler": euler_step, "Heun": heun_step, "RK4": rk4_step}

def solve(f, t0, y0, h, n, method="RK4"):
    step = STEPPERS[method]
    y = np.atleast_1d(np.array(y0, dtype=float))
    ts = t0 + h * np.arange(n + 1)
    ys = np.empty((n + 1, y.size)); ys[0] = y
    for i in range(n):
        ys[i + 1] = step(f, ts[i], ys[i], h)
    return ts, ys

def rk4_trace(f, t0, y0, h, n):
    """Return rows (n, t, y, k1, k2, k3, k4, y_next) for hand-calculation tables."""
    rows = []
    t, y = t0, np.atleast_1d(np.array(y0, dtype=float))
    for i in range(n):
        k1 = f(t, y); k2 = f(t + h/2, y + h/2*k1)
        k3 = f(t + h/2, y + h/2*k2); k4 = f(t + h, y + h*k3)
        yn = y + h/6*(k1 + 2*k2 + 2*k3 + k4)
        rows.append((i, t, y.copy(), k1, k2, k3, k4, yn.copy()))
        t, y = t + h, yn
    return rows

# ---------------- UAV models (upward / forward positive) ------------------
class Climb:
    """Vertical climb with quadratic drag: z' = v, v' = a - b v|v|."""
    def __init__(self, m=1.5, T=20.0, k=0.05):
        self.m, self.T, self.k = m, T, k
        self.a = (T - m * G) / m
        self.b = k / m
        self.vT = np.sqrt(self.a / self.b)
        self.w = np.sqrt(self.a * self.b)
    def f(self, t, y):
        z, v = y
        return np.array([v, self.a - self.b * v * abs(v)])
    def fv(self, t, v):
        return self.a - self.b * v * abs(v)
    def exact(self, t):
        t = np.asarray(t, float)
        v = self.vT * np.tanh(self.w * t)
        z = np.log(np.cosh(self.w * t)) / self.b
        return z, v

class LinearClimb:
    """Linear drag: v' = a - c/m v (exact, used as a warm-up)."""
    def __init__(self, m=1.5, T=18.0, c=0.5):
        self.m, self.T, self.c = m, T, c
        self.vT = (T - m*G)/c; self.tau = m/c
    def fv(self, t, v):
        return (self.T - self.m*G - self.c*v)/self.m
    def exact(self, t):
        return self.vT*(1 - np.exp(-np.asarray(t)/self.tau))

class Coast:
    """Horizontal coasting, thrust off: x' = u, u' = -b u|u|, exact u0/(1+b u0 t)."""
    def __init__(self, m=1.5, k=0.05, u0=12.0):
        self.b = k / m; self.u0 = u0
    def f(self, t, y):
        x, u = y
        return np.array([u, -self.b * u * abs(u)])
    def exact(self, t):
        t = np.asarray(t, float)
        s = 1 + self.b * self.u0 * t
        return np.log(s) / self.b, self.u0 / s

class Fall:
    """Motor failure: free fall with quadratic drag, downward velocity negative."""
    def __init__(self, m=1.5, k=0.05):
        self.b = k / m; self.vT = np.sqrt(G / self.b)
    def f(self, t, y):
        z, v = y
        return np.array([v, -G - self.b * v * abs(v)])
    def exact(self, t):
        t = np.asarray(t, float)
        v = -self.vT * np.tanh(G * t / self.vT)
        z = -np.log(np.cosh(G * t / self.vT)) / self.b
        return z, v

class Ramp:
    """Ramped thrust T(t) = T0 + r t (capped at Tmax), quadratic drag. No closed form."""
    def __init__(self, m=1.5, k=0.05, T0=None, r=1.0, Tmax=25.0):
        self.m, self.k, self.r, self.Tmax = m, k, r, Tmax
        self.T0 = m * G if T0 is None else T0
    def thrust(self, t):
        return np.minimum(self.T0 + self.r * t, self.Tmax)
    def f(self, t, y):
        z, v = y
        return np.array([v, (self.thrust(t) - self.m*G - self.k*v*abs(v)) / self.m])
