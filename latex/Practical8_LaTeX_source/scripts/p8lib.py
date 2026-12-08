"""Shared model and simulator for Practical 8 (PID-controlled altitude and attitude of a quadcopter).

Altitude plant (1D, vertical axis z positive up):
    m z'' = T - m g - c z' + d(t)
Attitude plant (pitch or roll, small angles):
    J theta'' = tau - b theta' + tau_d(t)
PID law with derivative on the measurement (no derivative kick):
    u = Kp e + Ki * integral(e) - Kd * dy/dt,   e = r - y
Two simulators are provided:
  * simulate_pid(...)  -- discrete-time controller (sample time h, zero-order hold) + RK4 plant
                          (the algorithm of the manual and the notebook);
  * continuous_pid(...) -- the ideal continuous closed loop integrated with solve_ivp (reference).
All parameters are illustrative example values, not measurements of a particular product.
"""
import numpy as np
from scipy.integrate import solve_ivp

g = 9.81
ALT = dict(m=1.5, c=0.5, Tmax=2 * 1.5 * 9.81)          # kg, N s/m, N (TWR = 2)
ALT["W"] = ALT["m"] * g                                   # 14.715 N
ATT = dict(J=0.02, b=0.01, taumax=0.6)                    # kg m^2, N m s/rad, N m
BASE = dict(Kp=6.0, Ki=1.5, Kd=3.7)                       # baseline altitude PID gains
ATT_GAINS = dict(Kp=0.8, Ki=1.0, Kd=0.17)                 # baseline attitude PID gains
R_ALT = 10.0                                              # target hover altitude [m]

CONTROLLERS = {                                           # the four comparison controllers
    "P":   dict(Kp=6.0, Ki=0.0, Kd=0.0),
    "PD":  dict(Kp=6.0, Ki=0.0, Kd=3.7),
    "PI":  dict(Kp=6.0, Ki=1.5, Kd=0.0),
    "PID": dict(Kp=6.0, Ki=1.5, Kd=3.7),
}


def altitude_rhs(z, v, T, d=0.0, m=ALT["m"], c=ALT["c"]):
    """Right-hand side of the altitude plant: returns (dz/dt, dv/dt)."""
    return v, (T - m * g - c * v + d) / m


def rk4_plant(f, y, u, h, t, dist):
    """One RK4 step of the 2-state plant y = [pos, vel] with the input u held constant."""
    def F(tt, yy):
        a, b = f(yy[0], yy[1], u, dist(tt))
        return np.array([a, b])
    k1 = F(t, y)
    k2 = F(t + h / 2, y + h / 2 * k1)
    k3 = F(t + h / 2, y + h / 2 * k2)
    k4 = F(t + h, y + h * k3)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate_pid(Kp, Ki, Kd, r=R_ALT, t_end=30.0, h=0.01, y0=(0.0, 0.0), plant="alt",
                 umin=-np.inf, umax=np.inf, antiwindup=False, dist=None, ground=True,
                 ref=None, noise=0.0, tau_f=0.0, seed=0, feedforward=0.0, mass=None):
    """Discrete PID (sample time h) + RK4 plant. Returns dict of arrays.
    plant='alt': u is the thrust T [N];  plant='att': u is the torque tau [N m].
    umin/umax: actuator limits; antiwindup: conditional integration (clamping);
    dist(t): disturbance force/torque; ref(t): set-point function (default constant r);
    noise: std of sensor noise on y; tau_f: time constant of a first-order filter on the D term;
    feedforward: constant added to u (e.g. a hover-thrust estimate); mass: actual drone mass (altitude plant)."""
    dist = dist or (lambda t: 0.0)
    ref = ref or (lambda t: r)
    if plant == "alt":
        mm = mass if mass is not None else ALT["m"]
        f = lambda p, v, u, d: altitude_rhs(p, v, u, d, m=mm)
    else:
        J, b = ATT["J"], ATT["b"]
        f = lambda p, v, u, d: (v, (u - b * v + d) / J)
        ground = False
    rng = np.random.default_rng(seed)
    n = int(round(t_end / h))
    t = np.arange(n + 1) * h
    Y = np.zeros((n + 1, 2)); U = np.zeros(n + 1); E = np.zeros(n + 1)
    P = np.zeros(n + 1); I = np.zeros(n + 1); D = np.zeros(n + 1); Ymeas = np.zeros(n + 1)
    y = np.array(y0, float); integ = 0.0; y_prev = y[0]; dterm = 0.0
    for k in range(n + 1):
        Y[k] = y
        ym = y[0] + (noise * rng.standard_normal() if noise > 0 else 0.0)   # 1. measure
        Ymeas[k] = ym
        e = ref(t[k]) - ym                                                   # 2. error
        dy = 0.0 if k == 0 else (ym - y_prev) / h                            # 3. derivative of measurement
        draw = -Kd * dy
        dterm = draw if tau_f <= 0 else dterm + h / (tau_f + h) * (draw - dterm)
        u_unsat = Kp * e + Ki * integ + dterm + feedforward                  # 4. PID law
        u = min(max(u_unsat, umin), umax)                                    # 5. actuator limits
        E[k], U[k] = e, u
        P[k], I[k], D[k] = Kp * e, Ki * integ, dterm
        if k == n:
            break
        # 6. integrate the error (clamping anti-windup: freeze when saturated and pushing further)
        if not (antiwindup and u != u_unsat and np.sign(e) == np.sign(u_unsat - u)):
            integ += e * h
        y_prev = ym
        y = rk4_plant(f, y, u, h, t[k], dist)                                # 7. plant ODE step
        if ground and y[0] < 0.0:                                            # 8. ground constraint
            y = np.array([0.0, max(y[1], 0.0)])
    return dict(t=t, y=Y[:, 0], v=Y[:, 1], u=U, e=E, P=P, I=I, D=D, ym=Ymeas)


def continuous_pid(Kp, Ki, Kd, r=R_ALT, t_end=30.0, n=3001, plant="alt", dist=None, tau_m=0.0):
    """Ideal continuous closed loop (no limits) integrated with solve_ivp (RK45, tight tolerances).
    tau_m > 0 adds a first-order motor lag: tau_m T' = u - T (altitude plant only)."""
    dist = dist or (lambda t: 0.0)
    if plant == "alt":
        m, c = ALT["m"], ALT["c"]
        W = ALT["W"]
    else:
        m, c = ATT["J"], ATT["b"]
        W = 0.0

    def f(t, s):
        if tau_m > 0:
            z, v, I, T = s
        else:
            z, v, I = s
        e = r - z
        u = Kp * e + Ki * I - Kd * v
        if tau_m > 0:
            return [v, (T - W - c * v + dist(t)) / m, e, (u - T) / tau_m]
        return [v, (u - W - c * v + dist(t)) / m, e]
    s0 = [0.0, 0.0, 0.0] + ([0.0] if tau_m > 0 else [])
    te = np.linspace(0, t_end, n)
    sol = solve_ivp(f, (0, t_end), s0, t_eval=te, rtol=1e-10, atol=1e-12, method="RK45")
    z, v, I = sol.y[0], sol.y[1], sol.y[2]
    u = Kp * (r - z) + Ki * I - Kd * v
    return dict(t=te, y=z, v=v, u=u, I=I)


def metrics(t, y, r=R_ALT, y0=0.0, band=0.02, final=None):
    """Step-response metrics. final: steady-state value (default: last sample).
    Rise time 10-90 % of the change; overshoot relative to the final value; settling in a +-2 % band
    of the change; steady-state error = r - final."""
    yf = y[-1] if final is None else final
    span = yf - y0
    i10 = np.argmax(y >= y0 + 0.1 * span); i90 = np.argmax(y >= y0 + 0.9 * span)
    ip = int(np.argmax(y))
    tr = t[i90] - t[i10]
    OS = max(0.0, (y[ip] - yf) / span * 100)
    out = np.where(np.abs(y - yf) > band * abs(span))[0]
    ts = t[out[-1] + 1] if len(out) and out[-1] + 1 < len(t) else (0.0 if not len(out) else np.nan)
    return dict(tr=tr, tp=t[ip], OS=OS, ts=ts, ess=r - yf, ypeak=y[ip], yf=yf)


def second_order(Kp, Kd, m=ALT["m"], c=ALT["c"]):
    """Natural frequency, damping ratio and classic formulas for the PD closed loop."""
    wn = np.sqrt(Kp / m); zeta = (c + Kd) / (2 * np.sqrt(m * Kp))
    out = dict(wn=wn, zeta=zeta)
    if zeta < 1:
        wd = wn * np.sqrt(1 - zeta**2)
        out.update(wd=wd, Tp=np.pi / wd, OS=100 * np.exp(-zeta * np.pi / np.sqrt(1 - zeta**2)),
                   Ts=4 / (zeta * wn))
    return out


def pid_poles(Kp, Ki, Kd, m=ALT["m"], c=ALT["c"]):
    """Closed-loop poles of m s^3 + (c+Kd) s^2 + Kp s + Ki (Ki = 0 -> second order)."""
    if Ki == 0:
        return np.roots([m, c + Kd, Kp])
    return np.roots([m, c + Kd, Kp, Ki])


def ki_critical(Kp, Kd, m=ALT["m"], c=ALT["c"]):
    """Routh-Hurwitz limit for the PID altitude loop: stable iff (c+Kd) Kp > m Ki."""
    return (c + Kd) * Kp / m


def ultimate_gain(tau_m, m=ALT["m"], c=ALT["c"]):
    """P-only with motor lag: tau m s^3 + (m + c tau) s^2 + c s + Kp. Returns (Ku, wu, Pu)."""
    wu = np.sqrt(c / (tau_m * m)); Ku = (m + c * tau_m) * wu**2
    return Ku, wu, 2 * np.pi / wu


def zn_pid(Ku, Pu):
    """Classic Ziegler-Nichols ultimate-cycle PID: Kp = 0.6 Ku, Ti = Pu/2, Td = Pu/8."""
    Kp = 0.6 * Ku; Ti = Pu / 2; Td = Pu / 8
    return dict(Kp=Kp, Ki=Kp / Ti, Kd=Kp * Td, Ti=Ti, Td=Td)


def gust(t0=20.0, dur=2.0, F=-6.0):
    """Rectangular vertical gust (downdraft for F < 0) of force F [N] from t0 for dur seconds."""
    return lambda t: F if t0 <= t < t0 + dur else 0.0
