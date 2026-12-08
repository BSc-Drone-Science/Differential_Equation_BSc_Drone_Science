"""Recompute every worked-example answer and answer-key value of Practical 3.

Run:  python3 verify_answers.py
Each line prints a label and the value quoted in the manual. Symbolic solutions are
checked with SymPy (substitution into the ODE and the initial conditions); numerical
values are checked against an independent RK4 / SciPy solution where that applies.
"""
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from shmlib import (G, amp_phase, shm_exact, rk4, euler, shm_rhs, pendulum_rhs,
                    pendulum_period_exact, pendulum_period_series, rk4_amplification,
                    GIMBAL, SLUNG, ARM, arm_model, ROTOR_BAND_RPM, N_BLADES)

t = sp.symbols("t", real=True)
ok = True


def show(label, val, fmt="{:.6g}"):
    print(f"{label:<58s} " + (fmt.format(val) if not isinstance(val, str) else val))


def check_ivp(label, w2, x0, v0, expr):
    """Check that expr solves x'' + w2 x = 0, x(0)=x0, x'(0)=v0 exactly (SymPy)."""
    global ok
    res = sp.simplify(sp.diff(expr, t, 2) + w2 * expr)
    c0 = sp.simplify(expr.subs(t, 0) - x0)
    c1 = sp.simplify(sp.diff(expr, t).subs(t, 0) - v0)
    good = res == 0 and c0 == 0 and c1 == 0
    ok &= good
    show(label, f"{expr}   [{'OK' if good else 'FAIL'}]")


def dsolve_ivp(w2, x0, v0):
    x = sp.Function("x")
    sol = sp.dsolve(sp.Eq(x(t).diff(t, 2) + w2 * x(t), 0), x(t),
                    ics={x(0): x0, x(t).diff(t).subs(t, 0): v0})
    return sp.simplify(sol.rhs)


def deg(r):
    return np.degrees(r)


print("=" * 90)
print("WORKED EXAMPLES (Chapter 8)")
print("=" * 90)
# W1
e = dsolve_ivp(16, 3, 0); check_ivp("W1 x''+16x=0, x0=3, v0=0", 16, 3, 0, e)
show("W1 period T = pi/2 (s)", np.pi / 2); show("W1 frequency f (Hz)", 2 / np.pi)
# W2
e = dsolve_ivp(9, 0, 6); check_ivp("W2 x''+9x=0, x0=0, v0=6", 9, 0, 6, e)
A, ph = amp_phase(0, 6, 3); show("W2 A, phi(rad)", f"{A:.6g}, {ph:.6g}")
# W3
m, k, x0 = 0.5, 200.0, 0.05; w = np.sqrt(k / m)
show("W3 omega (rad/s)", w); show("W3 f (Hz)", w / 2 / np.pi); show("W3 T (s)", 2 * np.pi / w)
show("W3 vmax (m/s)", x0 * w); show("W3 amax (m/s^2)", x0 * w**2)
show("W3 E (J)", 0.5 * k * x0**2)
show("W3 first time x=A/2 (s)  pi/(3 omega)", np.pi / (3 * w))
show("W3 speed at x=A/2 (m/s)", w * np.sqrt(x0**2 - (x0 / 2)**2))
# W4
A, ph = amp_phase(3, 4 * 2, 2)  # x0 = 3, v0 = 2*4 for 3cos2t + 4sin2t
show("W4 A", A); show("W4 phi (rad)", ph); show("W4 phi (deg)", deg(ph))
# W5
v0 = -2 * np.sqrt(3); A, ph = amp_phase(1, v0, 2)
show("W5 A", A); show("W5 phi (rad), pi/3 =", f"{ph:.6f}, {np.pi/3:.6f}")
check_ivp("W5 symbolic", 4, 1, -2 * sp.sqrt(3), 2 * sp.cos(2 * t + sp.pi / 3))
# W6 quadrant trap
A, ph = amp_phase(-2, -6, 3)
show("W6 A = 2 sqrt 2", A); show("W6 phi (rad), 3pi/4 =", f"{ph:.6f}, {3*np.pi/4:.6f}")
show("W6 naive arctan(-v0/(w x0)) (rad)", np.arctan(-(-6) / (3 * -2)))
check_ivp("W6 symbolic", 9, -2, -6, 2 * sp.sqrt(2) * sp.cos(3 * t + 3 * sp.pi / 4))
# W7 energy
m, k, A = 0.2, 80.0, 0.05; w = np.sqrt(k / m); E = 0.5 * k * A**2
v = w * np.sqrt(A**2 - 0.03**2)
show("W7 omega", w); show("W7 E (J)", E); show("W7 speed at x=0.03 (m/s)", v)
show("W7 KE at x=0.03 (J)", 0.5 * m * v**2); show("W7 PE at x=0.03 (J)", 0.5 * k * 0.03**2)
show("W7 x where KE=PE (m)  A/sqrt2", A / np.sqrt(2))
# W8 phase relationships, t-values for x = A cos(w t), w = 4
w = 4.0
for name, val in [("x=0 first", np.pi / (2 * w)), ("v min (most negative)", np.pi / (2 * w)),
                  ("a max positive", np.pi / w), ("period", 2 * np.pi / w)]:
    show(f"W8 time of {name} (s)", val)

# W9 gimbal
g = GIMBAL; kt = g["k_ball"] * g["n_balls"]; w = np.sqrt(kt / g["m"])
A, ph = amp_phase(g["x0"], g["v0"], w)
show("W9 k_total (N/m)", kt); show("W9 omega0 (rad/s)", w); show("W9 f0 (Hz)", w / 2 / np.pi)
show("W9 T (ms)", 2e3 * np.pi / w); show("W9 static sag mg/k (mm)", 1e3 * g["m"] * G / kt)
show("W9 A (mm)", 1e3 * A); show("W9 phi (rad)", ph); show("W9 phi (deg)", deg(ph))
show("W9 vmax (m/s)", A * w); show("W9 amax (m/s^2)", A * w**2); show("W9 amax/g", A * w**2 / G)
show("W9 E (mJ)", 1e3 * 0.5 * kt * A**2)
tz = (np.pi / 2 - ph) / w
show("W9 first time x=0 (ms)", 1e3 * tz)
tpk = (-ph) / w
show("W9 first positive peak time (ms)", 1e3 * tpk)
# numerical cross-check
tt, Y = rk4(shm_rhs(w), 0.0, [g["x0"], g["v0"]], 1e-4, 2000)
xe, ve, _ = shm_exact(tt, g["x0"], g["v0"], w)
show("W9 RK4 h=0.1ms max |x err| over 0.2 s (m)", np.max(np.abs(Y[:, 0] - xe)), "{:.3e}")
# W10 isolator selection
fn_target = 20.0; m = 0.5; ktot = m * (2 * np.pi * fn_target)**2
show("W10 k_total for fn=20 Hz (N/m)", ktot); show("W10 per ball (N/m)", ktot / 4)
f_exc = 6000 / 60 * 1; r = f_exc / fn_target; TR = 1 / abs(1 - r**2)
show("W10 1P at 6000 rpm (Hz)", f_exc); show("W10 r", r); show("W10 TR", TR)
show("W10 isolation (%)", 100 * (1 - TR))
f_bp = 6000 / 60 * 2; r2 = f_bp / fn_target
show("W10 blade-pass (Hz), r, TR", f"{f_bp:.6g}, {r2:.6g}, {1/abs(1-r2**2):.6g}")
# W11 slung load
s = SLUNG; L = s["L"]; th0 = np.radians(s["theta0_deg"]); w = np.sqrt(G / L)
T0 = 2 * np.pi / w
show("W11 omega (rad/s)", w); show("W11 T0 (s)", T0); show("W11 f (Hz)", 1 / T0)
show("W11 theta0 (rad)", th0); show("W11 arc amplitude L th0 (m)", L * th0)
show("W11 horizontal L sin th0 (m)", L * np.sin(th0))
show("W11 max angular speed (rad/s)", w * th0); show("W11 max payload speed (m/s)", L * w * th0)
show("W11 sin th0 vs th0 rel err (%)", 100 * (th0 - np.sin(th0)) / np.sin(th0))
Tex = pendulum_period_exact(L, th0); Tser = pendulum_period_series(L, th0)
show("W11 exact period (s)", Tex); show("W11 series period (s)", Tser)
show("W11 exact/T0 - 1 (%)", 100 * (Tex / T0 - 1))
show("W11 rise height L(1-cos th0) (m)", L * (1 - np.cos(th0)))
show("W11 E = m g L(1-cos) (J)", s["m"] * G * L * (1 - np.cos(th0)))
# W12 propeller arm
a = arm_model(**ARM); b = arm_model(**ARM, include_arm_mass=True)
show("W12 I (m^4)", a["I"], "{:.5e}"); show("W12 EI (N m^2)", a["EI"])
show("W12 k = 3EI/L^3 (N/m)", a["k"]); show("W12 omega (rad/s)", a["w"]); show("W12 fn (Hz)", a["f"])
show("W12 arm mass (kg)", a["m_arm"]); show("W12 m_eff with 33/140 (kg)", b["m_eff"])
show("W12 fn with arm mass (Hz)", b["f"])
lo, hi = ROTOR_BAND_RPM
show("W12 1P band (Hz)", f"{lo/60:.6g} - {hi/60:.6g}")
show("W12 blade-pass band (Hz)", f"{N_BLADES*lo/60:.6g} - {N_BLADES*hi/60:.6g}")
show("W12 margin lowest 1P / fn", (lo / 60) / a["f"])
show("W12 rpm at which 1P = fn", 60 * a["f"]); show("W12 rpm at which 2P = fn", 60 * a["f"] / 2)
c = arm_model(**{**ARM, "L": 0.20})
show("W12b fn for L=0.20 m (Hz)", c["f"]); show("W12b k (N/m)", c["k"])
show("W12b scaling (0.25/0.20)^1.5", (0.25 / 0.20)**1.5)
d = arm_model(**{**ARM, "L": 0.16})
show("W12c fn for L=0.16 m (Hz)", d["f"])
show("W12c ratio fn/ highest 1P", d["f"] / (hi / 60))
show("W12c ratio lowest 2P/fn", (N_BLADES * lo / 60) / d["f"])
# W13 Euler vs RK4 energy
w, h = 1.0, 0.1
show("W13 Euler per-step energy factor 1+h^2w^2", 1 + (h * w)**2)
show("W13 Euler factor after 100 steps", (1 + (h * w)**2)**100)
R = rk4_amplification(1j * h * w)
show("W13 RK4 |R|^2 per step", abs(R)**2, "{:.12f}")
show("W13 RK4 energy factor after 100 steps", abs(R)**200, "{:.10f}")
tt, Y = euler(shm_rhs(w), 0, [1.0, 0.0], h, 100)
show("W13 Euler simulated E100/E0", (Y[-1, 0]**2 + Y[-1, 1]**2))
tt, Y = rk4(shm_rhs(w), 0, [1.0, 0.0], h, 100)
show("W13 RK4 simulated E100/E0", (Y[-1, 0]**2 + Y[-1, 1]**2), "{:.10f}")
# one RK4 step by hand (Table): x''+x=0, x0=1, v0=0, h=0.1
f = shm_rhs(1.0); y = np.array([1.0, 0.0]); hh = 0.1
k1 = f(0, y); k2 = f(0, y + hh / 2 * k1); k3 = f(0, y + hh / 2 * k2); k4 = f(0, y + hh * k3)
y1 = y + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
for nm, kk in zip(["k1", "k2", "k3", "k4", "y1"], [k1, k2, k3, k4, y1]):
    show(f"W14 {nm}", f"({kk[0]:.10f}, {kk[1]:.10f})")
show("W14 exact cos(0.1), -sin(0.1)", f"({np.cos(0.1):.10f}, {-np.sin(0.1):.10f})")
show("W14 error in x", abs(y1[0] - np.cos(0.1)), "{:.3e}")

print("=" * 90)
print("ANSWER KEY (Chapter 11)")
print("=" * 90)
show("B1 omega, T", f"5, {2*np.pi/5:.6g}")
check_ivp("B2", 49, 2, 0, dsolve_ivp(49, 2, 0))
check_ivp("B3", sp.pi**2, 0, sp.pi, dsolve_ivp(sp.pi**2, 0, sp.pi))
w = np.sqrt(50 / 2); show("B4 omega f T", f"{w:.6g}, {w/2/np.pi:.6g}, {2*np.pi/w:.6g}")
k = 0.3 * G / 0.0245; w = np.sqrt(G / 0.0245)
show("B5 k, omega, f", f"{k:.6g}, {w:.6g}, {w/2/np.pi:.6g}")
w = 2 * np.pi * 5; show("B6 vmax amax", f"{0.04*w:.6g}, {0.04*w**2:.6g}")
show("B7 T (L=0.994)", 2 * np.pi * np.sqrt(0.994 / G))
show("B8 C1, C2", f"{5*np.cos(np.pi/6):.6g}, {5*np.sin(np.pi/6):.6g}")
show("B9 roots r^2+36=0", str(sp.solve(sp.Symbol('r')**2 + 36)))
show("B10 E, PE, KE at x=0.05", f"{0.5*100*0.01:.6g}, {0.5*100*0.05**2:.6g}, {0.5-0.125:.6g}")
show("B11 e^{i pi/3}", f"{np.cos(np.pi/3):.6g} + {np.sin(np.pi/3):.6g} i")
show("B12 d2/dt2 of 4cos(5t): a(0)", -4 * 25)

A, ph = amp_phase(np.sqrt(3), 2, 2); show("I1 A, phi  (-pi/6 = -0.523599)", f"{A:.6g}, {ph:.6f}")
check_ivp("I1 symbolic", 4, sp.sqrt(3), 2, 2 * sp.cos(2 * t - sp.pi / 6))
A, ph = amp_phase(-1, -np.sqrt(3), 1); show("I2 A, phi  (2pi/3 = 2.094395)", f"{A:.6g}, {ph:.6f}")
check_ivp("I2 symbolic", 1, -1, -sp.sqrt(3), 2 * sp.cos(t + 2 * sp.pi / 3))
show("I3 t (s), x (m)", f"{np.pi/60:.6g}, {0.1*np.cos(np.pi/6):.6g}")
# I4: average KE = E/2 symbolic
Aa, ww, mm = sp.symbols("A omega m", positive=True)
KE = sp.Rational(1, 2) * mm * (Aa * ww * sp.sin(ww * t))**2
avg = sp.simplify(sp.integrate(KE, (t, 0, 2 * sp.pi / ww)) / (2 * sp.pi / ww))
show("I4 <KE> over period", str(avg))
w = np.sqrt(G / 0.04)
show("I5 omega, T, amax", f"{w:.6g}, {2*np.pi/w:.6g}, {0.03*w**2:.6g}")
show("I5 k (N/m)", 0.4 * G / 0.04)
A, ph = amp_phase(0.02, 0.5, 25); show("I6 A, vmax", f"{A:.6g}, {A*25:.6g}")
w = np.sqrt(4 * 1600 / 0.8); show("I7 omega, f", f"{w:.6g}, {w/2/np.pi:.6g}")
T = 2 * np.pi * np.sqrt(1.5 / G); show("I8 T, f, T(3 m)", f"{T:.6g}, {1/T:.6g}, {T*np.sqrt(2):.6g}")
show("I9 k_par, k_ser, w_par, w_ser", f"900, 200, {np.sqrt(900):.6g}, {np.sqrt(200):.6g}")
x0 = 0.05 * np.cos(np.pi / 4); v0 = -0.05 * 20 * np.sin(np.pi / 4); a0 = -400 * x0
show("I10 x0, v0, a0", f"{x0:.6g}, {v0:.6g}, {a0:.6g}")
# I11: time for gimbal to travel from +A to -A = T/2
w = np.sqrt(5000 / 0.5); show("I11 T/2 (ms)", 1e3 * np.pi / w)
# I12 double mass -> f / sqrt2
show("I12 factor", 1 / np.sqrt(2))

m = 0.5; w_req = 0.12 / 1e-3; k_req = m * w_req**2
show("A1 omega_req, k_req, per ball, fn", f"{w_req:.6g}, {k_req:.6g}, {k_req/4:.6g}, {w_req/2/np.pi:.6g}")
L = 2.0; v0 = 0.5; w = np.sqrt(G / L)
show("A2 arc amp (m), theta_max (rad, deg), T",
     f"{v0/w:.6g}, {v0/w/L:.6g}, {deg(v0/w/L):.6g}, {2*np.pi/w:.6g}")
show("A2 horizontal amp L sin(theta_max)", L * np.sin(v0 / w / L))
th = np.radians(30); L = 1.0
T0 = 2 * np.pi * np.sqrt(L / G); Te = pendulum_period_exact(L, th); Ts = pendulum_period_series(L, th)
show("A3 T0, T_series, T_exact", f"{T0:.6g}, {Ts:.6g}, {Te:.6g}")
show("A3 % error of small-angle T0", 100 * (Te - T0) / Te)
sol = solve_ivp(pendulum_rhs(G, L), [0, 3], [th, 0], rtol=1e-12, atol=1e-12, dense_output=True,
                events=lambda tt, y: y[1])
ev = sol.t_events[0]; ev = ev[ev > 1e-6]
show("A3 numerical period (2 x first v=0 time)", 2 * ev[0])
c = arm_model(**{**ARM, "L": 0.20}); a = arm_model(**ARM)
show("A4 fn L=0.25, L=0.20", f"{a['f']:.6g}, {c['f']:.6g}")
h, w = 0.01, 10.0
show("A5 Euler factor per step, after 1 s", f"{1+(h*w)**2:.6g}, {(1+(h*w)**2)**100:.6g}")
R = abs(rk4_amplification(1j * h * w))**2
show("A5 RK4 factor per step, after 1 s", f"{R:.15f}, {R**100:.12f}")
show("A5 RK4 1 - |R|^2  (approx (hw)^6/72)", f"{1-R:.6e}, {(h*w)**6/72:.6e}")
m, k = 0.5, 5000.0; w = np.sqrt(k / m); A = 3e-3; E = 0.5 * k * A**2
show("A6 E (J), area pi A (A w), 2 pi E/(m w)",
     f"{E:.6g}, {np.pi*A*A*w:.6g}, {2*np.pi*E/(m*w):.6g}")
U0, aa, m = 0.02, 0.01, 0.05; show("A7 omega, f", f"{np.sqrt(U0/(m*aa**2)):.6g}, {np.sqrt(U0/(m*aa**2))/2/np.pi:.6g}")
w2 = (0.6**2 - 0.4**2) / (9e-6 - 1e-6); w = np.sqrt(w2); A = np.sqrt(0.16 / w2 + 9e-6)
show("A8 omega, A (mm), f", f"{w:.6g}, {1e3*A:.6g}, {w/2/np.pi:.6g}")
# A9: vertical spring gimbal sag and frequency link f = (1/2pi) sqrt(g/delta)
delta = 1e-3; show("A9 f from 1 mm sag (Hz)", np.sqrt(G / delta) / 2 / np.pi)
# A10 critical rpm for a 2-blade rotor exciting the 61.5 Hz arm at 2P
show("A10 rpm 1P=fn, 2P=fn", f"{60*a['f']:.6g}, {30*a['f']:.6g}")

print("=" * 90)
print("ALL SYMBOLIC CHECKS PASSED" if ok else "SOME SYMBOLIC CHECK FAILED")

print("=" * 90)
print("MINI-PROJECT (Chapter 9)")
m, fexc, TRmax, v0, Amax = 0.65, 120.0, 0.05, 0.2, 3e-3
rmin = np.sqrt(1 + 1 / TRmax); f0max = fexc / rmin; kmax = m * (2 * np.pi * f0max)**2
wmin = v0 / Amax; kmin = m * wmin**2
show("MP r_min, f0_max (Hz), k_max (N/m)", f"{rmin:.6g}, {f0max:.6g}, {kmax:.6g}")
show("MP w_min, f0_min (Hz), k_min (N/m)", f"{wmin:.6g}, {wmin/2/np.pi:.6g}, {kmin:.6g}")

print("=" * 90)
print("EXTRA WORKED EXAMPLES W15-W17")
g_ = GIMBAL; kt = 4 * g_["k_ball"]; m = g_["m"]; w = np.sqrt(kt / m); dst = m * G / kt
show("W15 delta_st (mm)", 1e3 * dst); show("W15 x(t) amplitude (mm)", 1e3 * dst)
show("W15 max stretch 2 delta (mm)", 2e3 * dst); show("W15 a(0) = delta w^2 (m/s^2)", dst * w**2)
show("W15 vmax (m/s)", dst * w); show("W15 max isolator force k*2delta (N)", kt * 2 * dst)
check_ivp("W15 symbolic (mm units)", 10000, -sp.Rational(981, 1000), 0,
          -sp.Rational(981, 1000) * sp.cos(100 * t))
f = 40 / 2.0; w = 2 * np.pi * f; amax = 12.0
show("W16 f, omega", f"{f:.6g}, {w:.6g}"); show("W16 A (mm)", 1e3 * amax / w**2)
show("W16 vmax (m/s)", amax / w); show("W16 k for m=0.45 (N/m)", 0.45 * w**2)
L, th = 1.2, np.radians(20)
T0 = 2 * np.pi * np.sqrt(L / G)
show("W17 T0, series, exact", f"{T0:.6g}, {pendulum_period_series(L, th):.6g}, {pendulum_period_exact(L, th):.6g}")
show("W17 % diff", 100 * (pendulum_period_exact(L, th) / T0 - 1))
show("W17 sin vs theta rel err %", 100 * (th - np.sin(th)) / th)
sol = solve_ivp(pendulum_rhs(G, L), [0, 10 * T0], [th, 0], rtol=1e-12, atol=1e-12, dense_output=True)
tt = np.array([10 * T0]); show("W17 nonlinear theta at t=10 T0 (deg)", np.degrees(sol.sol(tt)[0][0]))
show("W17 phase lag after 10 T0 (deg of cycle)", 360 * 10 * (1 - T0 / pendulum_period_exact(L, th)))
show("Sec 7.4 k from measured 14 Hz, m=0.5 (N/m)", 0.5 * (2 * np.pi * 14)**2)
show("Sec 7.4 softer than 5000 by (%)", 100 * (1 - 0.5 * (2 * np.pi * 14)**2 / 5000))
w = 100.0; T = 2 * np.pi / w; tt, Y = rk4(shm_rhs(w), 0, [2e-3, 0.3], 0.5e-3, int(round(3 * T / 0.5e-3)))
show("Sec 6.6/9.5 RK4 h=0.5 ms max |x err| over 3 periods (m)", np.max(np.abs(Y[:, 0] - shm_exact(tt, 2e-3, 0.3, w)[0])), "{:.3e}")
