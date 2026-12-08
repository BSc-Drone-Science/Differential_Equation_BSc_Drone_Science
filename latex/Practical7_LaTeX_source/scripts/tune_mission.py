"""One-off tuning of the open-loop mission schedule (run once; results rounded to 0.1 s and
copied into p7lib.MISSION).  Phase by phase, with SciPy root finding."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from p7lib import DRONE, G, drag

m, W = DRONE["m"], DRONE["W"]

def run(y0, T, th, dur):
    th = np.radians(th)
    def f(t, y):
        Dx, Dz = drag(y[2], y[3])
        return [y[2], y[3], (T*np.sin(th) - Dx)/m, (T*np.cos(th) - m*G - Dz)/m]
    if dur <= 0: return np.array(y0, float)
    return solve_ivp(f, (0, dur), y0, rtol=1e-11, atol=1e-11).y[:, -1]

y0 = np.zeros(4)
Z_CRUISE, X_TARGET = 30.0, 200.0
# 1-2 climb at 1.30 W then brake at 0.70 W so that vz = 0 at z = 30 m
def t2_of(t1):
    y1 = run(y0, 1.3*W, 0, t1)
    return brentq(lambda t2: run(y1, 0.7*W, 0, t2)[3], 0.01, 20)
def ztop(t1):
    y1 = run(y0, 1.3*W, 0, t1); return run(y1, 0.7*W, 0, t2_of(t1))[1] - Z_CRUISE
t1 = round(brentq(ztop, 1, 8), 1); t2 = round(t2_of(t1), 1)
y = run(run(y0, 1.3*W, 0, t1), 0.7*W, 0, t2); print("climb", t1, t2, y)
# 3 accelerate at 25 deg to the 12-deg trim speed
vtrim = np.sqrt(m*G*np.tan(np.radians(12))/DRONE["k"])
TA = W/np.cos(np.radians(25))
t3 = round(brentq(lambda s: run(y, TA, 25, s)[2] - vtrim, 0.1, 20), 1)
y = run(y, TA, 25, t3); print("accel", t3, y, vtrim)
# 4-5 cruise at 12 deg, then brake at -25 deg until vx = 0, ending at x = 200 m
TC = W/np.cos(np.radians(12))
def tb_of(yc): return brentq(lambda s: run(yc, TA, -25, s)[2], 0.1, 20)
def xend(tc):
    yc = run(y, TC, 12, tc); return run(yc, TA, -25, tb_of(yc))[0] - X_TARGET
t4 = round(brentq(xend, 1, 40), 1); yc = run(y, TC, 12, t4); t5 = round(tb_of(yc), 1)
y = run(yc, TA, -25, t5); print("cruise/brake", t4, t5, y)
# 6 hover 5 s
y = run(y, W, 0, 5.0); print("hover", y)
# 7-8 descent at 0.90 W then flare at 1.10 W; flare ends with vz = -0.8 m/s at z = 1.5 m
def tf_of(t6):
    y6 = run(y, 0.9*W, 0, t6); return brentq(lambda s: run(y6, 1.1*W, 0, s)[3] + 0.8, 0.01, 30)
def zf(t6):
    y6 = run(y, 0.9*W, 0, t6); return run(y6, 1.1*W, 0, tf_of(t6))[1] - 1.5
t6 = round(brentq(zf, 2.0, 10), 1); t7 = round(tf_of(t6), 1)
y = run(run(y, 0.9*W, 0, t6), 1.1*W, 0, t7); print("descent/flare", t6, t7, y)
print("durations", t1, t2, t3, t4, t5, 5.0, t6, t7)
