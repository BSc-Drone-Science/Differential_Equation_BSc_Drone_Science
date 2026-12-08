"""Shared model and solvers for Practical 7: trajectory simulation of a drone (basic model).

Point-mass model of a multirotor in the vertical x-z plane (x forward, z up):
    dx/dt  = vx
    dz/dt  = vz
    dvx/dt = ( T sin(theta) - Dx ) / m
    dvz/dt = ( T cos(theta) - m g - Dz ) / m
Drag acts on the air-relative velocity v_rel = (vx - wx, vz - wz):
    linear    D = c * v_rel
    quadratic D = k * |v_rel| * v_rel,   k = 0.5 * rho * CdA
All drone numbers are ILLUSTRATIVE example values for a small delivery quadcopter.
"""
import numpy as np

G = 9.81                 # m/s^2
RHO = 1.225              # kg/m^3, sea-level ISA air density
DRONE = dict(m=1.5,      # kg, all-up mass
             CdA=0.05,   # m^2, drag area C_D * A (illustrative)
             c=0.25,     # N s/m, linear-drag coefficient (illustrative, low-speed model)
             TWR=2.0)    # maximum thrust-to-weight ratio
DRONE["k"] = 0.5 * RHO * DRONE["CdA"]          # 0.030625 kg/m
DRONE["W"] = DRONE["m"] * G                    # 14.715 N
DRONE["Tmax"] = DRONE["TWR"] * DRONE["W"]      # 29.43 N

# --------------------------------------------------------------------------------------
# Mission schedule of the delivery quadcopter: (name, t_start, t_end, thrust/W, pitch deg)
# Times were tuned once (scripts/verify_answers.py) and rounded to 0.1 s; the schedule is
# open-loop, exactly what a student would type into the simulator.
# --------------------------------------------------------------------------------------
MISSION = [
    ("Takeoff climb",   0.0,  3.9, 1.30,   0.0),
    ("Climb brake",     3.9,  6.5, 0.70,   0.0),
    ("Accelerate",      6.5,  9.2, None,  25.0),   # None -> T = W / cos(theta) (altitude hold)
    ("Cruise",          9.2, 26.6, None,  12.0),
    ("Brake",          26.6, 28.5, None, -25.0),
    ("Hover",          28.5, 33.5, 1.00,   0.0),
    ("Descent",        33.5, 40.1, 0.90,   0.0),
    ("Flare",          40.1, 43.8, 1.10,   0.0),
    ("Touchdown",      43.8, 60.0, 0.98,   0.0),
]
PHASE_COLORS = ["#2e8b57", "#7fb77e", "#e07a1f", "#0f7c8c", "#c0392b", "#6c3483", "#4a90d9", "#b7950b", "#12355b"]


def schedule(t, mission=MISSION, W=None):
    """Return (thrust [N], pitch [rad], phase index) commanded at time t."""
    W = DRONE["W"] if W is None else W
    for i, (_, t0, t1, tw, th) in enumerate(mission):
        if t0 <= t < t1 or (i == len(mission) - 1 and t >= t0):
            thr = np.radians(th)
            T = W / np.cos(thr) if tw is None else tw * W
            return T, thr, i
    return 0.0, 0.0, len(mission) - 1


def drag(vx, vz, model="quad", c=None, k=None, wind=(0.0, 0.0)):
    """Aerodynamic drag force (Dx, Dz) opposing the air-relative velocity."""
    c = DRONE["c"] if c is None else c
    k = DRONE["k"] if k is None else k
    ux, uz = vx - wind[0], vz - wind[1]
    if model == "none":
        return 0.0, 0.0
    if model == "linear":
        return c * ux, c * uz
    s = np.hypot(ux, uz)
    return k * s * ux, k * s * uz


def make_rhs(ctrl, m=None, model="quad", c=None, k=None, wind=None):
    """Build f(t, y) for y = [x, z, vx, vz].  ctrl(t) -> (T, theta).  wind(t) -> (wx, wz)."""
    m = DRONE["m"] if m is None else m
    windf = wind if wind is not None else (lambda t: (0.0, 0.0))

    def f(t, y, u=None):
        x, z, vx, vz = y
        T, th = (ctrl(t) if u is None else u)[:2]
        Dx, Dz = drag(vx, vz, model, c, k, windf(t))
        ax = (T * np.sin(th) - Dx) / m
        az = (T * np.cos(th) - m * G - Dz) / m
        if z <= 0.0 and az < 0.0 and vz <= 0.0:   # on the ground: the ground pushes back
            az = 0.0; ax = 0.0
        return np.array([vx, vz, ax, az])
    return f


def rk4_step(f, t, y, h, u=None):
    """One classical RK4 step.  u = control (T, theta) held constant over the step, or None."""
    k1 = f(t, y, u)
    k2 = f(t + h / 2, y + h / 2 * k1, u)
    k3 = f(t + h / 2, y + h / 2 * k2, u)
    k4 = f(t + h, y + h * k3, u)
    return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate(f, y0, t_end, h=0.01, stop_on_landing=True, t_arm=1.0, ctrl=None):
    """Fixed-step RK4 with the ground constraint z >= 0.

    If ctrl is given, the command (T, theta) is sampled once per step at the step midpoint and
    held constant during the step (zero-order hold, as in a real flight controller); this keeps
    the phase switches clean.  After every step: if z < 0 the drone has touched the ground ->
    z = 0, velocity = 0.  If stop_on_landing, the run ends at the first touchdown after t_arm s."""
    n = int(round(t_end / h))
    t = h * np.arange(n + 1); Y = np.zeros((n + 1, 4))
    Y[0] = y0
    for i in range(n):
        u = None if ctrl is None else ctrl(t[i] + h / 2)
        y = rk4_step(f, t[i], Y[i], h, u)
        if y[1] < 0.0:                       # ground constraint z >= 0
            y[1] = 0.0; y[2] = 0.0; y[3] = 0.0
            Y[i + 1] = y
            if stop_on_landing and t[i + 1] > t_arm:
                return t[:i + 2], Y[:i + 2]
        Y[i + 1] = y
    return t, Y


def mission_ctrl(mission=MISSION, W=None):
    return lambda t: schedule(t, mission, W)


def run_mission(model="quad", h=0.01, mission=MISSION, wind=None, k=None, c=None, m=None, W=None):
    ctrl = mission_ctrl(mission, W)
    f = make_rhs(ctrl, m=m, model=model, k=k, c=c, wind=wind)
    return simulate(f, np.zeros(4), mission[-1][2], h, ctrl=ctrl)


# --------------------------------------------------------------------------------------
# analytic 1D vertical solutions (used for verification)
# --------------------------------------------------------------------------------------
def vert_vacuum(t, T, m=1.5):
    a = T / m - G
    return 0.5 * a * t**2, a * t


def vert_linear(t, T, m=1.5, c=0.25):
    vinf = (T - m * G) / c; tau = m / c
    v = vinf * (1 - np.exp(-t / tau))
    z = vinf * (t - tau * (1 - np.exp(-t / tau)))
    return z, v


def vert_quad_climb(t, T, m=1.5, k=DRONE["k"]):
    """Climb from rest with T > mg and quadratic drag: v = vt tanh(a t / vt)."""
    a = T / m - G
    vt = np.sqrt((T - m * G) / k)
    v = vt * np.tanh(a * t / vt)
    z = vt**2 / a * np.log(np.cosh(a * t / vt))
    return z, v


def vert_quad_descent(t, T, m=1.5, k=DRONE["k"]):
    """Descent from rest with T < mg: speed downward s = vt tanh(b t / vt)."""
    b = G - T / m
    vt = np.sqrt((m * G - T) / k)
    s = vt * np.tanh(b * t / vt)
    d = vt**2 / b * np.log(np.cosh(b * t / vt))
    return -d, -s


def trim_speed(theta_deg, m=1.5, k=DRONE["k"]):
    """Steady level-flight speed at pitch theta (T cos th = mg, T sin th = k v^2)."""
    return np.sqrt(m * G * np.tan(np.radians(theta_deg)) / k)


def max_level_speed(TWR, m=1.5, k=DRONE["k"]):
    """Fastest level flight with T = TWR*mg: cos th = 1/TWR, k v^2 = mg sqrt(TWR^2 - 1)."""
    return np.sqrt(m * G * np.sqrt(TWR**2 - 1) / k)
