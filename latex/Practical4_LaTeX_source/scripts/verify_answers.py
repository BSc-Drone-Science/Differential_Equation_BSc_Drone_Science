"""Recompute every worked-example answer and answer-key value of Practical 4.

Run:  python3 verify_answers.py
Symbolic solutions are checked with SymPy by substitution into the ODE and the initial
conditions; numerical values are cross-checked against the closed form and/or RK4.
Exit status is non-zero if any check fails.
"""
import sys
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar, brentq
from dampedlib import (params, c_for_zeta, exact, rhs, rk4, roots, log_decrement_to_zeta,
                       zeta_to_log_decrement, overshoot, settle_exact, settling_time,
                       PITCH, GEAR, GIMBAL)

t = sp.symbols("t", real=True)
ok = True


def show(label, val, fmt="{:.6g}"):
    print(f"{label:<62s} " + (fmt.format(val) if not isinstance(val, str) else val))


def check_ivp(label, a, b, c, x0, v0, expr):
    """Check that expr solves a x'' + b x' + c x = 0, x(0)=x0, x'(0)=v0 exactly."""
    global ok
    res = sp.simplify(a * sp.diff(expr, t, 2) + b * sp.diff(expr, t) + c * expr)
    c0 = sp.simplify(expr.subs(t, 0) - x0)
    c1 = sp.simplify(sp.diff(expr, t).subs(t, 0) - v0)
    good = res == 0 and c0 == 0 and c1 == 0
    ok &= bool(good)
    show(label, f"{expr}   [{'OK' if good else 'FAIL'}]")


def dsolve(a, b, c, x0, v0):
    x = sp.Function("x")
    sol = sp.dsolve(sp.Eq(a * x(t).diff(t, 2) + b * x(t).diff(t) + c * x(t), 0), x(t),
                    ics={x(0): x0, x(t).diff(t).subs(t, 0): v0})
    return sp.simplify(sol.rhs)


def agree(label, a, b, tol=1e-9):
    global ok
    good = abs(a - b) <= tol * max(1, abs(a), abs(b))
    ok &= good
    show(label, f"{a:.8g} vs {b:.8g}  [{'OK' if good else 'FAIL'}]")


def cross_check_closed_form(m, c, k, x0, v0, T=5.0):
    """closed form vs solve_ivp (tight tolerances)"""
    wn, z, _ = params(m, c, k)
    s = solve_ivp(rhs(wn, z), (0, T), [x0, v0], rtol=1e-11, atol=1e-13, dense_output=True)
    tt = np.linspace(0, T, 501)
    return np.max(np.abs(s.sol(tt)[0] - exact(tt, wn, z, x0, v0)[0]))


print("=" * 96)
print("CHAPTER 2 PREREQUISITE EXAMPLES")
print("=" * 96)
show("P1 roots of r^2+5r+6", str(np.roots([1, 5, 6])))
show("P1 roots of r^2+4r+4", str(np.roots([1, 4, 4])))
show("P1 roots of r^2+2r+5", str(np.roots([1, 2, 5])))
show("P2 e^{-t/tau} at t=tau, 2tau, 3tau, 4tau, 5tau", str(np.round(np.exp(-np.arange(1, 6)), 4)))
show("P2 half-life ln2*tau with tau=0.5 s", np.log(2) * 0.5)
show("P3 hover torque check, 15 deg in rad", np.radians(15))

print("=" * 96)
print("WORKED EXAMPLES")
print("=" * 96)
# W1 classification
for lab, (m, c, k) in {"W1a": (1, 2, 10), "W1b": (2, 8, 8), "W1c": (0.5, 6, 4)}.items():
    wn, z, reg = params(m, c, k)
    show(f"{lab} m={m}, c={c}, k={k}: wn, zeta, regime", f"{wn:.4f}, {z:.4f}, {reg}")
show("W1a omega_d", np.sqrt(10) * np.sqrt(1 - 0.1))
show("W1c roots", str(roots(np.sqrt(8), 6 / (2 * np.sqrt(2)))))
# W2 underdamped
e = dsolve(1, 2, 5, 1, 0); check_ivp("W2 x''+2x'+5x=0, x0=1, v0=0", 1, 2, 5, 1, 0, e)
check_ivp("W2 hand form", 1, 2, 5, 1, 0, sp.exp(-t) * (sp.cos(2 * t) + sp.sin(2 * t) / 2))
show("W2 envelope amplitude sqrt(1+1/4)", np.sqrt(1.25))
show("W2 phase atan2(-0.5,1) (rad)", np.arctan2(-0.5, 1))
show("W2 x(pi/2)= -e^{-pi/2}", -np.exp(-np.pi / 2))
show("W2 first zero crossing t (tan2t=-2)", (np.pi - np.arctan(2)) / 2)
# W3 critical
check_ivp("W3 x''+6x'+9x=0, x0=2, v0=0", 1, 6, 9, 2, 0, (2 + 6 * t) * sp.exp(-3 * t))
check_ivp("W3b x0=2, v0=-10", 1, 6, 9, 2, -10, (2 - 4 * t) * sp.exp(-3 * t))
show("W3b zero crossing t", 0.5)
tmin = 0.5 + 1 / 3  # x' = (-4 - 3(2-4t)) e^{-3t} = (12 t - 10) e^{-3t}
show("W3b time of minimum (s) 10/12", 10 / 12)
show("W3b minimum value (2-4t)e^{-3t} at t=5/6", (2 - 4 * 5 / 6) * np.exp(-2.5))
# W4 overdamped
e = dsolve(1, 5, 4, 1, 0); check_ivp("W4 x''+5x'+4x=0, x0=1, v0=0", 1, 5, 4, 1, 0, e)
check_ivp("W4 hand form", 1, 5, 4, 1, 0, sp.Rational(4, 3) * sp.exp(-t) - sp.Rational(1, 3) * sp.exp(-4 * t))
show("W4 zeta", 5 / (2 * 2))
show("W4 x(1)", 4 / 3 * np.exp(-1) - 1 / 3 * np.exp(-4))
# W5 log decrement
d = np.log(12.0 / 7.5); z = log_decrement_to_zeta(d); wd = 2 * np.pi / 0.80; wn = wd / np.sqrt(1 - z**2)
show("W5 delta = ln(12/7.5)", d); show("W5 zeta", z); show("W5 zeta approx delta/2pi", d / 2 / np.pi)
show("W5 omega_d (rad/s)", wd); show("W5 omega_n (rad/s)", wn)
J = 0.030; show("W5 with J=0.030: k = J wn^2", J * wn**2); show("W5 c = 2 zeta J wn", 2 * z * J * wn)
show("W5 Q = 1/(2 zeta)", 1 / (2 * z))
# W6 Q factor and energy per cycle
z = 0.02; d = zeta_to_log_decrement(z); frac = 1 - np.exp(-2 * d)
show("W6 zeta=0.02: Q", 1 / (2 * z)); show("W6 delta", d)
show("W6 fraction of energy lost per cycle", frac); show("W6 2pi / fraction", 2 * np.pi / frac)
show("W6 cycles until amplitude 1/e  = 1/delta", 1 / d)
# W7 landing gear critical damping
m, k = GEAR["m"], GEAR["k"]
show("W7 c_crit (N s/m)", c_for_zeta(m, k, 1)); show("W7 omega_n (rad/s)", np.sqrt(k / m))
show("W7 zeta with c = 60", params(m, 60, k)[1])
# W8 UAV pitch underdamped
J, kt, th0 = PITCH["J"], PITCH["k"], PITCH["theta0_deg"]
wn = np.sqrt(kt / J)
show("W8 omega_n", wn)
for z in PITCH["zetas"]:
    show(f"W8 c for zeta={z}", c_for_zeta(J, kt, z))
z = 0.2; wd = wn * np.sqrt(1 - z**2)
show("W8 omega_d", wd); show("W8 damped period Td", 2 * np.pi / wd)
show("W8 time of first undershoot pi/wd", np.pi / wd)
show("W8 first undershoot angle (deg)", -th0 * overshoot(z))
show("W8 overshoot ratio", overshoot(z))
show("W8 second peak (deg) at Td", th0 * overshoot(z)**2)
show("W8 envelope estimate 4/(zeta wn)", 4 / (z * wn))
ts = settle_exact(wn, z, np.radians(th0), 0.0); show("W8 exact 2% settling (s)", ts)
th, w = exact(np.array([np.pi / wd]), wn, z, np.radians(th0), 0)
agree("W8 closed form at pi/wd vs formula (deg)", np.degrees(th[0]), -th0 * overshoot(z))
show("W8 peak pitch rate (deg/s)", np.degrees(np.max(np.abs(exact(np.linspace(0, 2, 200001), wn, z, np.radians(th0), 0)[1]))))
# W9 critical and overdamped pitch
z = 1.0; ts = settle_exact(wn, z, np.radians(th0), 0.0); show("W9 critical 2% settling (s)", ts)
check_ivp("W9 critical closed form (deg)", 1, 12, 36, 15, 0, 15 * (1 + 6 * t) * sp.exp(-6 * t))
f = lambda tt: (1 + 6 * tt) * np.exp(-6 * tt) - 0.02
show("W9 root (1+6t)e^{-6t}=0.02", brentq(f, 0.1, 5))
show("W9 critical peak rate (deg/s) = 15 wn/e", th0 * wn / np.e)
z = 2.0; r = np.sort(roots(wn, z).real)[::-1]
show("W9 overdamped roots", str(r)); show("W9 dominant time constant (s)", -1 / r[0])
r1, r2 = r
C1 = (0 - r2 * th0) / (r1 - r2); C2 = (r1 * th0 - 0) / (r1 - r2)
show("W9 overdamped C1, C2 (deg)", f"{C1:.6f}, {C2:.6f}")
check_ivp("W9 overdamped closed form", 1, 24, 36, 15, 0,
          15 * ((2 + sp.sqrt(3)) / (2 * sp.sqrt(3)) * sp.exp((-12 + 6 * sp.sqrt(3)) * t)
                - (2 - sp.sqrt(3)) / (2 * sp.sqrt(3)) * sp.exp((-12 - 6 * sp.sqrt(3)) * t)))
ts = settle_exact(wn, z, np.radians(th0), 0.0); show("W9 overdamped 2% settling (s)", ts)
show("W9 overdamped peak rate (deg/s)", np.degrees(np.max(np.abs(exact(np.linspace(0, 3, 300001), wn, z, np.radians(th0), 0)[1]))))
show("W9 critical theta at t=0.5 (deg)", th0 * (1 + 3) * np.exp(-3))
show("W9 overdamped theta at t=0.5 (deg)", np.degrees(exact(np.array([0.5]), wn, 2.0, np.radians(th0), 0)[0][0]))
show("W9 underdamped theta at t=0.5 (deg)", np.degrees(exact(np.array([0.5]), wn, 0.2, np.radians(th0), 0)[0][0]))
# W10 gimbal PD
Jg, Kp, zg = GIMBAL["J"], GIMBAL["Kp"], GIMBAL["zeta"]
wn = np.sqrt(Kp / Jg); Kd = 2 * zg * np.sqrt(Kp * Jg)
show("W10 omega_n", wn); show("W10 Kd", Kd); show("W10 poles", str(roots(wn, zg)))
show("W10 overshoot %", 100 * overshoot(zg)); show("W10 omega_d", wn * np.sqrt(1 - zg**2))
show("W10 peak time pi/wd", np.pi / (wn * np.sqrt(1 - zg**2)))
show("W10 estimate 4/(zeta wn)", 4 / (zg * wn))
show("W10 exact 2% settling (release from rest)", settle_exact(wn, zg, 1.0, 0.0))
show("W10 Kd for zeta=1", 2 * np.sqrt(Kp * Jg))
show("W10 exact 2% settling zeta=1", settle_exact(wn, 1.0, 1.0, 0.0))
# W11 landing gear peak compression and force vs zeta
m, k, v0 = GEAR["m"], GEAR["k"], GEAR["v0"]
wn = np.sqrt(k / m)


def gear_peaks(z, T=0.3, n=300001):
    tt = np.linspace(0, T, n)
    x, v = exact(tt, wn, z, 0.0, v0)
    c = c_for_zeta(m, k, z)
    F = -(k * x + c * v)            # force transmitted to the airframe (upward positive)
    return -x.min(), F.max(), c


show("W11 undamped peak compression |v0|/wn (m)", abs(v0) / wn)
show("W11 undamped peak force k|v0|/wn (N)", k * abs(v0) / wn)
for z in (0.2, 0.3, 0.5, 1.0, 2.0):
    xm, Fm, c = gear_peaks(z)
    show(f"W11 zeta={z}: c, max compression (mm), peak force (N)", f"{c:.4g}, {1000*xm:.4f}, {Fm:.4f}")
res = minimize_scalar(lambda z: gear_peaks(z, n=60001)[1], bounds=(0.05, 1.5), method="bounded",
                      options={"xatol": 1e-6})
zopt = res.x
xm, Fm, c = gear_peaks(zopt)
show("W11 zeta minimising peak force", zopt); show("W11 min peak force (N)", Fm)
show("W11 c at optimum", c); show("W11 compression at optimum (mm)", 1000 * xm)
show("W11 critical: initial damper force c|v0| (N)", c_for_zeta(m, k, 1) * abs(v0))
# W12 s-plane
p = complex(-3, 4); wn = abs(p); z = -p.real / wn
show("W12 omega_n, zeta", f"{wn}, {z}"); show("W12 m=2: k, c", f"{2*wn**2}, {2*2*z*wn}")
show("W12 omega_d, overshoot %", f"{p.imag}, {100*overshoot(z):.4f}")
# W13 energy dissipation of UAV pitch zeta=0.2
J, kt = PITCH["J"], PITCH["k"]; th0r = np.radians(15)
E0 = 0.5 * kt * th0r**2; z = 0.2; d = zeta_to_log_decrement(z)
show("W13 E0 (J)", E0); show("W13 delta for zeta=0.2", d)
show("W13 E after one damped period (J)", E0 * np.exp(-2 * d))
show("W13 fraction remaining", np.exp(-2 * d))
c = c_for_zeta(J, kt, z); wn = np.sqrt(kt / J)
tt = np.linspace(0, 2 * np.pi / (wn * np.sqrt(1 - z**2)), 200001)
x, v = exact(tt, wn, z, th0r, 0); P = c * v**2
show("W13 c (N m s/rad)", c); show("W13 peak dissipation power (W)", P.max())
Ediss = np.trapezoid(P, tt); show("W13 integral c v^2 over one period (J)", Ediss)
agree("W13 energy balance E0 - E(Td) vs integral", E0 - E0 * np.exp(-2 * d), Ediss, tol=1e-6)
# W14 fastest 2 % settling for release from rest
def ts_of_z(z):
    return settle_exact(1.0, z, 1.0, 0.0, t_end=40, n=200001)


zz = np.linspace(0.3, 1.3, 2001); tsz = np.array([ts_of_z(z) for z in zz])
i = np.argmin(tsz)
show("W14 zeta giving fastest 2% settling (grid 0.0005)", zz[i]); show("W14 wn*ts at that zeta", tsz[i])
show("W14 wn*ts at zeta=1", ts_of_z(1.0)); show("W14 wn*ts at zeta=0.5", ts_of_z(0.5))
show("W14 wn*ts at zeta=0.7071", ts_of_z(1 / np.sqrt(2))); show("W14 wn*ts at zeta=2", ts_of_z(2.0))
show("W14 overshoot at optimum %", 100 * overshoot(zz[i]))
show("W14 pitch (wn=6) optimum settling (s)", tsz[i] / 6)

print("=" * 96)
print("ANSWER KEY: BEGINNER")
print("=" * 96)
for lab, (a, b, c) in {"B1": (1, 4, 13), "B2": (1, 8, 16), "B3": (1, 7, 10)}.items():
    wn, z, reg = params(a, b, c)
    show(f"{lab} roots / wn / zeta / regime", f"{roots(wn, z)}, {wn:.4f}, {z:.4f}, {reg}")
show("B4 c_crit m=2,k=50", c_for_zeta(2, 50, 1))
wn, z, _ = params(1, 0.6, 9); show("B5 wn, zeta, wd", f"{wn}, {z:.4f}, {wn*np.sqrt(1-z*z):.4f}")
show("B6 Q for zeta=0.025", 1 / (2 * 0.025))
check_ivp("B7 general (C1=1,C2=1 instance)", 1, 2, 1, 1, 0, (1 + t) * sp.exp(-t))
e = dsolve(1, 4, 3, 0, 2); check_ivp("B8", 1, 4, 3, 0, 2, sp.exp(-t) - sp.exp(-3 * t))
show("B9 tau = 1/(zeta wn) for zeta=0.1, wn=10", 1 / (0.1 * 10))
show("B10 delta for zeta=0.1", zeta_to_log_decrement(0.1))
show("B11 zeta for c=3, m=0.5, k=18", params(0.5, 3, 18)[1])
show("B12 15 deg in rad; 0.5 rad in deg", f"{np.radians(15):.6f}, {np.degrees(0.5):.4f}")

print("=" * 96)
print("ANSWER KEY: INTERMEDIATE")
print("=" * 96)
check_ivp("I1", 1, 2, 10, 1, 0, sp.exp(-t) * (sp.cos(3 * t) + sp.sin(3 * t) / 3))
d = np.log(20 / 14); show("I2 delta, zeta", f"{d:.6f}, {log_decrement_to_zeta(d):.6f}")
d = np.log(10 / 2) / 5; show("I3 delta, zeta", f"{d:.6f}, {log_decrement_to_zeta(d):.6f}")
show("I4 roll wn, c_crit", f"{np.sqrt(0.8/0.02):.6f}, {c_for_zeta(0.02, 0.8, 1):.6f}")
show("I5 overshoot % zeta=0.5", 100 * overshoot(0.5))
check_ivp("I6", 1, 20, 100, sp.Rational(1, 10), -2, (sp.Rational(1, 10) - t) * sp.exp(-10 * t))
show("I6 min value at t=0.2", -0.1 * np.exp(-2))
r = np.sort(roots(4, 1.5).real)[::-1]; show("I7 roots, dominant tau", f"{r}, {-1/r[0]:.6f}")
d = zeta_to_log_decrement(0.1); show("I8 E0, E at next positive peak", f"{0.5*100*0.01}, {0.5*np.exp(-2*d):.6f}")
show("I9 power c v^2 (c=2, v=0.5)", 2 * 0.25)
show("I10 critical c for J=0.03,k=1.08 ; time to 2% (s)", f"{c_for_zeta(0.03,1.08,1):.4f}, {settle_exact(6,1,1,0):.4f}")
wn = 6; z = 0.2
show("I11 theta at t=1 s, zeta=0.2 (deg)", np.degrees(exact(np.array([1.0]), wn, z, np.radians(15), 0)[0][0]))
show("I12 Q from half-power? Q=wn/(2 zeta wn): zeta from Q=8", 1 / 16)

print("=" * 96)
print("ANSWER KEY: ADVANCED")
print("=" * 96)
show("A1 zeta from delta = 1", log_decrement_to_zeta(1.0))
J, Kp = 0.003, 0.75; wn = np.sqrt(Kp / J); Kd = 2 * 0.6 * np.sqrt(Kp * J)
show("A2 wn, Kd, overshoot %, peak time", f"{wn:.4f}, {Kd:.5f}, {100*overshoot(0.6):.4f}, {np.pi/(wn*0.8):.5f}")
m, k, v0 = 0.5, 5000.0, -2.0; wn = np.sqrt(k / m)
tt = np.linspace(0, 0.3, 300001); x, v = exact(tt, wn, 0.5, 0, v0); c = c_for_zeta(m, k, 0.5)
show("A3 c_crit, c(zeta=0.5)", f"{c_for_zeta(m,k,1)}, {c}")
show("A3 max compression (mm), peak force (N)", f"{-1000*x.min():.4f}, {(-(k*x+c*v)).max():.4f}")
show("A3 undamped compression (mm)", 1000 * abs(v0) / wn)
show("A4 Kp, Kd, zeta, wn", f"{0.05*25}, {0.05*8}, {4/5}, 5")
show("A5 = W14 (fastest settling zeta)", zz[i])
rr = np.roots([1, 20, 16]); show("A6 c where poles meet (m=1,k=16)", 2 * np.sqrt(16))
show("A6 poles at c=20", str(np.sort(rr)))
show("A6 poles at c=4", str(np.roots([1, 4, 16])))
tt, y = rk4(rhs(2.0, 0.1), [1.0, 0.0], 0, 5, 0.01)
xe = exact(tt, 2.0, 0.1, 1.0, 0.0)[0]
show("A7 RK4 h=0.01 x(5)", y[-1, 0]); show("A7 exact x(5)", xe[-1]); show("A7 max |error| on [0,5]", np.max(np.abs(y[:, 0] - xe)))
tt2, y2 = rk4(rhs(2.0, 0.1), [1.0, 0.0], 0, 5, 0.02)
show("A7 error ratio h=0.02/h=0.01 (expect ~16)", np.max(np.abs(y2[:, 0] - exact(tt2, 2.0, 0.1, 1, 0)[0])) / np.max(np.abs(y[:, 0] - xe)))
# A8 energy derivative symbolic
m_, c_, k_ = sp.symbols("m c k", positive=True)
x = sp.Function("x")(t)
E = m_ * x.diff(t)**2 / 2 + k_ * x**2 / 2
dE = sp.diff(E, t).subs(x.diff(t, 2), (-c_ * x.diff(t) - k_ * x) / m_)
show("A8 dE/dt simplified", str(sp.simplify(dE)))


print("=" * 96)
print("TABLE: Q-factor table in Chapter 4 (zeta, Q, delta, e^-delta, overshoot %, wd/wn)")
print("=" * 96)
for z in (0.01, 0.05, 0.1, 0.2, 0.5, 1 / np.sqrt(2)):
    d = zeta_to_log_decrement(z)
    show(f"zeta={z:.4f}", f"Q={1/(2*z):.4f}  delta={d:.4f}  e^-d={np.exp(-d):.4g}  OS={100*overshoot(z):.2f}%  wd/wn={np.sqrt(1-z*z):.5f}")
show("SymPy listing: c=2,6,10 with m=1,k=9,x0=1,v0=0", "")
for c in (2, 6, 10):
    show(f"   c={c}", str(dsolve(1, c, 9, 1, 0)))

print("=" * 96)
print("CHAPTER 5 VERIFICATION TEXT: RK4 h=0.01 max error (deg) for pitch cases")
print("=" * 96)
for z in (0.2, 1.0, 2.0):
    tt_, yy_ = rk4(rhs(6.0, z), [np.radians(15), 0.0], 0, 4, 0.01)
    show(f"zeta={z}", np.degrees(np.max(np.abs(yy_[:, 0] - exact(tt_, 6.0, z, np.radians(15), 0)[0]))))
print("=" * 96)
print("CHAPTER 6 APPLICATION NUMBERS")
print("=" * 96)
J, kk = 0.020, 1.08; wr = np.sqrt(kk / J); zr = 0.36 / (2 * np.sqrt(kk * J))
show("roll wn, zeta with c=0.36, ts, c_crit", f"{wr:.4f}, {zr:.4f}, {settle_exact(wr, zr, 1, 0):.4f}, {c_for_zeta(J, kk, 1):.4f}")
show("overshoot at zeta=0.3 (%)", 100 * overshoot(0.3))
Jg, Kp = 0.002, 0.5; wg = np.sqrt(Kp / Jg)
for z in (0.1, 0.4, 1 / np.sqrt(2), 1.0, 2.0):
    show(f"gimbal zeta={z:.4f}: Kd (mN m s/rad), OS %, ts", f"{2*z*np.sqrt(Kp*Jg)*1000:.2f}, {100*overshoot(z) if z<1 else 0:.2f}, {settle_exact(wg, z, 1, 0):.4f}")
show("gimbal Kd at zeta=0.78 (mN m s/rad)", 2 * 0.78 * np.sqrt(Kp * Jg) * 1000)
d = 0.360285; zl = log_decrement_to_zeta(d); wdl = 2 * np.pi / 0.83
show("logdec synthetic: zeta, wd, wn, true wn", f"{zl:.5f}, {wdl:.4f}, {wdl/np.sqrt(1-zl*zl):.4f}, {2*np.pi*1.2:.4f}")
show("logdec errors: zeta %, wn %", f"{100*abs(zl-0.06)/0.06:.2f}, {100*abs(wdl/np.sqrt(1-zl*zl)-2*np.pi*1.2)/(2*np.pi*1.2):.2f}")

print("=" * 96)
print("CROSS-CHECKS: closed form vs solve_ivp (max abs difference)")
print("=" * 96)
for (m, c, k, x0, v0) in [(1, 2, 5, 1, 0), (1, 6, 9, 2, 0), (1, 5, 4, 1, 0), (1, 6, 9, 2, -10),
                          (0.03, 0.072, 1.08, np.radians(15), 0), (0.03, 0.36, 1.08, np.radians(15), 0),
                          (0.03, 0.72, 1.08, np.radians(15), 0), (0.6, 60, 6000, 0, -1.5)]:
    err = cross_check_closed_form(m, c, k, x0, v0, T=3.0)
    good = err < 1e-8; ok &= good
    show(f"m={m}, c={c}, k={k}", f"{err:.2e}  [{'OK' if good else 'FAIL'}]")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
