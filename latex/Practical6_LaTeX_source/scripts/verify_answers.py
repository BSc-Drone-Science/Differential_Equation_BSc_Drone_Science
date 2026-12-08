"""Recompute every number quoted in the worked examples and the answer key of Practical 6.
python3 verify_answers.py > ../answers_check.txt"""
import numpy as np
from fractions import Fraction as F
from p6lib import *

np.set_printoptions(precision=6, suppress=True)
L = 0.2


def hdr(s):
    print("\n" + "=" * 70 + "\n" + s + "\n" + "=" * 70)


def exact_ftcs_fraction(u, r, nsteps, right="D"):
    u = [F(v) for v in u]; r = F(r); out = [u[:]]
    for _ in range(nsteps):
        un = u[:]
        for i in range(1, len(u) - 1):
            u[i] = un[i] + r * (un[i + 1] - 2 * un[i] + un[i - 1])
        if right == "N":
            u[-1] = un[-1] + 2 * r * (un[-2] - un[-1])
        out.append(u[:])
    return out


def show(levels):
    for n, u in enumerate(levels):
        print(f"  n={n}: " + ", ".join(str(float(v)) for v in u))


hdr("Materials: alpha = k/(rho c)")
for k, v in MATERIALS.items():
    print(f"  {k:32s} alpha = {diffusivity(**v):.4e} m^2/s")
print("  first-mode time constant L^2/(pi^2 alpha), L=0.2: Al %.2f s, CF %.1f s" %
      (L ** 2 / (np.pi ** 2 * ALPHA_AL), L ** 2 / (np.pi ** 2 * ALPHA_CF)))
print("  Al L=0.1: %.2f s" % (0.01 / (np.pi ** 2 * ALPHA_AL)))

hdr("W1: 5 nodes, r = 1/4, three steps (Dirichlet 85 / 25)")
dx = 0.05; dt = 0.25 * dx ** 2 / ALPHA_AL
print(f"  dx = {dx} m, dt = r dx^2/alpha = {dt:.4f} s")
lv = exact_ftcs_fraction([85, 25, 25, 25, 25], F(1, 4), 4); show(lv)
xs = np.array([0.05, 0.10, 0.15])
print("  exact at t = 3 dt =", round(3 * dt, 3), "s:", arm_exact(xs, 3 * dt))
print("  exact at t = 4 dt:", arm_exact(xs, 4 * dt))
# with N = 41 fine grid at the same time

hdr("W2: r = 1/2 (limit), W3: r = 1 (unstable)")
show(exact_ftcs_fraction([85, 25, 25, 25, 25], F(1, 2), 3))
print("  dt(r=1/2) =", 0.5 * dx ** 2 / ALPHA_AL)
show(exact_ftcs_fraction([85, 25, 25, 25, 25], 1, 4))

hdr("W4: insulated hub end (Neumann ghost node), r = 1/4, start from steady line")
show(exact_ftcs_fraction([85, 70, 55, 40, 25], F(1, 4), 3, right="N"))

hdr("W5: stability limits, dx = 5 mm")
for nm, a in [("Al", ALPHA_AL), ("CF", ALPHA_CF)]:
    dtm = 0.5 * 0.005 ** 2 / a
    print(f"  {nm}: dt_max = {dtm:.4f} s, steps for 600 s = {int(np.ceil(600 / dtm))}")
dt04 = 0.4 * 0.005 ** 2 / ALPHA_AL
print("  r = 0.4 Al: dt =", dt04, " steps for 600 s:", int(round(600 / dt04)))


def tri_solve(A, b):
    return np.linalg.solve(np.array(A, float), np.array(b, float))


hdr("W6: BTCS one step, r = 1, 5 nodes")
print("  ", tri_solve([[3, -1, 0], [-1, 3, -1], [0, -1, 3]], [110, 25, 50]))
print("   check Thomas:", thomas(np.array([0, -1, -1.]), np.array([3, 3, 3.]), np.array([-1, -1, 0.]), np.array([110, 25, 50.])))
print("  exact at t = 4*9.054 s = r=1 dt:", 1.0 * dx ** 2 / ALPHA_AL, arm_exact(xs, dx ** 2 / ALPHA_AL))

hdr("W7: Crank-Nicolson one step, r = 1")
print("  ", tri_solve([[2, -0.5, 0], [-0.5, 2, -0.5], [0, -0.5, 2]], [97.5, 25, 37.5]))
print("   via theta_scheme:", theta_scheme(np.array([85, 25, 25, 25, 25.]), 1.0, 1, 0.5, 85, 25)[-1])
print("   BTCS via theta_scheme:", theta_scheme(np.array([85, 25, 25, 25, 25.]), 1.0, 1, 1.0, 85, 25)[-1])

hdr("W8: exact series, mid-arm")
tau1 = L ** 2 / (np.pi ** 2 * ALPHA_AL)
print("  tau1 =", tau1)
print("  one-term estimate time to within 1 K at mid-arm: t = tau1 ln(120/pi) =", tau1 * np.log(120 / np.pi))
from scipy.optimize import brentq
tt = brentq(lambda t: 55 - arm_exact(0.1, t) - 1.0, 10, 2000)
print("  full series:", tt)
for t in (30, 60, 120, 300):
    print(f"  u(L/2, {t}) = {float(arm_exact(0.1, t)):.3f}")
print("  CF mid-arm at 120 s:", float(arm_exact(0.1, 120, alpha=ALPHA_CF)), " at 600 s:", float(arm_exact(0.1, 600, alpha=ALPHA_CF)))
print("  Cu mid-arm 120 s:", float(arm_exact(0.1, 120, alpha=diffusivity(**MATERIALS['Copper']))))
print("  SS mid-arm 120 s:", float(arm_exact(0.1, 120, alpha=diffusivity(**MATERIALS['Stainless steel 304']))))
tcf = brentq(lambda t: 55 - arm_exact(0.1, t, alpha=ALPHA_CF) - 1.0, 10, 50000)
print("  CF time to within 1 K at mid-arm:", tcf)

hdr("W9: von Neumann")
print("  G(pi, r=0.6) =", amplification(np.pi, 0.6))
print("  steps to amplify 1e-16 to 1: ", np.log(1e16) / np.log(1.4))
print("  G(pi, r=0.4) =", amplification(np.pi, 0.4), " G(pi/2,0.4) =", amplification(np.pi / 2, 0.4),
      " exact e^{-r th^2}:", np.exp(-0.4 * np.pi ** 2), np.exp(-0.4 * np.pi ** 2 / 4))
print("  G CN r=2 theta=pi:", amplification(np.pi, 2, 0.5), " BTCS:", amplification(np.pi, 2, 1.0))
print("  G CN r=40 theta=pi:", amplification(np.pi, 40, 0.5))

hdr("W10: arm with prop-wash convection (fin)")
beta, m2, Ac, P = tube_fin(**ARM_TUBE); m = np.sqrt(m2)
k = 167.0
print(f"  Ac = {Ac*1e6:.1f} mm^2, P = {P*1000:.0f} mm, beta = {beta:.5f} 1/s, m = {m:.3f} 1/m, mL = {m*L:.3f}")
u_mid = 25 + 60 * np.sinh(m * 0.1) / np.sinh(m * L)
print("  steady u(100 mm) =", u_mid, "  (no convection: 55)")
q0 = k * Ac * m * 60 * np.cosh(m * L) / np.sinh(m * L)
qL = k * Ac * m * 60 / np.sinh(m * L)
print(f"  heat drawn from motor q(0) = {q0:.3f} W, heat reaching hub q(L) = {qL:.3f} W, convected = {q0-qL:.3f} W")
print(f"  no convection heat through arm = {k*Ac*60/L:.3f} W")
x, dxx, dtt = arm_grid(41, 0.4)
u0 = np.full(41, 25.0); u0[0] = 85
U = ftcs(u0, 0.4, int(round(1200 / dtt)), left=("D", 85.0), right=("D", 25.0), beta_dt=beta * dtt, u_inf=25.0)
print("  FTCS steady check u(100 mm) at 1200 s:", U[-1][20])
print("  max |FTCS - analytic| at 1200 s:", np.max(np.abs(U[-1] - (25 + 60 * np.sinh(m * (L - x)) / np.sinh(m * L)))))

hdr("W11: heatsink strip")
b, m2 = fin_beta(**SINK); m = np.sqrt(m2); Ls = SINK["L"]
w, th, h = SINK["w"], SINK["t"], SINK["h"]; Pp, Acc = 2 * (w + th), w * th
print(f"  P = {Pp*1000:.0f} mm, Ac = {Acc*1e6:.0f} mm^2, beta = {b:.5f} 1/s, m^2 = {m2:.2f}, m = {m:.3f}, mL = {m*Ls:.4f}")
print("  tip T =", 25 + 30 / np.cosh(m * Ls), " mid T =", 25 + 30 * np.cosh(m * Ls / 2) / np.cosh(m * Ls))
M = np.sqrt(h * Pp * k * Acc) * 30
print(f"  q_f = {M*np.tanh(m*Ls):.4f} W,  efficiency = {np.tanh(m*Ls)/(m*Ls):.4f},  infinite-fin q = {M:.4f} W")
print("  L for 90% of infinite fin:", np.arctanh(0.9) / m, " mL =", np.arctanh(0.9))
N = 49; xx = np.linspace(0, Ls, N); dx_s = xx[1] - xx[0]; r = 0.45; dt_s = r * dx_s ** 2 / ALPHA_AL
u0 = np.full(N, 25.0); u0[0] = 55.0
U = ftcs(u0, r, int(round(600 / dt_s)), left=("D", 55.0), right=("N", 0.0), beta_dt=b * dt_s, u_inf=25.0)
tts = np.arange(U.shape[0]) * dt_s
tip_ss = 25 + 30 / np.cosh(m * Ls)
k1 = np.argmax(np.abs(U[:, -1] - tip_ss) < 1.0)
print(f"  dx = {dx_s*1000:.2f} mm, dt = {dt_s:.4f} s; FTCS tip at 600 s = {U[-1][-1]:.4f}; tip within 1 K at t = {tts[k1]:.1f} s")
print("  slowest decay rate lambda1 = alpha((pi/2L)^2 + m^2) =", ALPHA_AL * ((np.pi / (2 * Ls)) ** 2 + m2),
      " tau =", 1 / (ALPHA_AL * ((np.pi / (2 * Ls)) ** 2 + m2)))
print("  h = 50: m =", np.sqrt(50 * Pp / (k * Acc)), " tip =", 25 + 30 / np.cosh(np.sqrt(50 * Pp / (k * Acc)) * Ls))

hdr("Answer key: beginner")
print("  B3 forward (x^2, x=1, h=0.1):", ((1.1) ** 2 - 1) / 0.1, " central:", ((1.1) ** 2 - 0.9 ** 2) / 0.2)
print("  B4 second diff x^3:", (1.1 ** 3 - 2 + 0.9 ** 3) / 0.01)
print("  B5 r =", 1e-4 * 0.4 / 0.01 ** 2)
print("  B6 dt_max Al dx=2mm:", 0.5 * 0.002 ** 2 / ALPHA_AL)
show(exact_ftcs_fraction([100, 50, 20, 10, 0], F(1, 5), 1))
print("  B8 steady 50 mm:", 85 - 300 * 0.05, " q =", 167 * 300, "W/m^2")

hdr("Answer key: intermediate")
print("  I1 = W1 step 4 above")
lv = [F(60), F(40), F(30), F(30)]; r = F(3, 10)
out = [lv[:]]
for _ in range(2):
    un = lv[:]
    for i in (1, 2):
        lv[i] = un[i] + r * (un[i + 1] - 2 * un[i] + un[i - 1])
    lv[3] = un[3] + 2 * r * (un[2] - un[3])
    out.append(lv[:])
print("  I2 (Neumann right, r=0.3):"); show(out)
print("  I3 CF dx=10mm dt_max:", 0.5 * 0.01 ** 2 / ALPHA_CF)
print("  I5 Al N=81 r=0.5 dt:", 0.5 * 0.0025 ** 2 / ALPHA_AL, " steps for 600 s:", int(np.ceil(600 / (0.5 * 0.0025 ** 2 / ALPHA_AL))))
print("  I7 BTCS r=0.5:", tri_solve([[2, -0.5, 0], [-0.5, 2, -0.5], [0, -0.5, 2]], [67.5, 25, 37.5]))
m50 = np.sqrt(50 * Pp / (k * Acc))
print("  I8 h=50 m, mL, tip:", m50, m50 * Ls, 25 + 30 / np.cosh(m50 * Ls))

hdr("Answer key: advanced")
q0 = 2.0 / 60e-6; G = q0 / 167
print(f"  A3 q0 = {q0:.1f} W/m^2, gradient = {G:.2f} K/m, u(0) = {25+G*0.2:.2f} C")
Gr = 2000 * 60 / (167 + 2000 * 0.2)
print(f"  A4 Robin hub: G = {Gr:.3f} K/m, u(L) = {85-Gr*0.2:.3f} C, flux = {167*Gr:.0f} W/m^2")
print("  A6 = W11 90% length")
