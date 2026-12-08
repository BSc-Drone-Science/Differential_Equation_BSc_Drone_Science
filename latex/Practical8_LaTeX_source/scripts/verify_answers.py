"""Recompute every number quoted in the Practical 8 manual (worked examples, tables, answer key)."""
import numpy as np
from p8lib import *

H = 0.002
m, c, W, Tm = ALT["m"], ALT["c"], ALT["W"], ALT["Tmax"]
f3 = lambda x: f"{x:.4f}"
def met(G, final=None, **kw):
    d = simulate_pid(**G, t_end=kw.pop("t_end", 60), h=H, **kw)
    return metrics(d["t"], d["y"], r=kw.get("r", R_ALT), final=final), d
def pm(tag, M):
    print(f"{tag:<34s} tr={M['tr']:.3f}  tp={M['tp']:.3f}  OS={M['OS']:.2f}%  ts={M['ts']:.3f}  ess={M['ess']:.4f}  peak={M['ypeak']:.3f}")

print("=== Model ===")
print("m, c, W, Tmax:", m, c, f3(W), f3(Tm))
print("\n=== Comparison table: discrete PID (500 Hz) and continuous loop, ideal actuator ===")
for name, G in CONTROLLERS.items():
    fin = R_ALT - W / G["Kp"] if G["Ki"] == 0 else R_ALT
    M, d = met(G, final=fin)
    pm(name + " (500 Hz)", M)
    cc = continuous_pid(**G, t_end=60, n=60001); pm(name + " (continuous)", metrics(cc["t"], cc["y"], final=fin))
    print("   poles:", np.round(pid_poles(**G), 4), " peak thrust", round(d["u"].max(), 2), " min thrust", round(d["u"].min(), 2))
print("max |discrete - continuous| altitude, PID, h=0.002:",
      np.max(np.abs(np.interp(continuous_pid(**BASE, t_end=20, n=4001)["t"], *(lambda d: (d["t"], d["y"]))(simulate_pid(**BASE, t_end=20, h=H))) - continuous_pid(**BASE, t_end=20, n=4001)["y"])))

print("\n=== W1/W2: P-only steady state ===")
print("ess Kp=6:", f3(W / 6), " z_inf:", f3(10 - W / 6), "  Kp for ess<=0.5:", f3(W / 0.5))
print("\n=== W3/W4: PD second-order numbers ===")
for Kp, Kd in [(6, 3.7), (6, 0), (6, 2.0), (6, 5.5), (10, 4), (16, 3.7)]:
    so = second_order(Kp, Kd); print(Kp, Kd, {k: round(float(v), 4) for k, v in so.items()})
print("Kd critical (Kp=6):", 2 * np.sqrt(m * 6) - c)
z = 0.7; wn = 2.0; print("Nise rise-time approx:", (1 - 0.4167 * z + 2.917 * z**2) / wn)
print("\n=== W5: integral at steady state I_inf = mg/Ki ===")
for Ki in (1.5, 3.0): print(Ki, f3(W / Ki))
d = simulate_pid(**BASE, t_end=40, h=H); print("simulated I-term at 40 s:", f3(d["I"][-1]), " integral state:", f3(d["I"][-1] / 1.5))
print("\n=== W6: Routh limits ===")
print("PID Ki_crit (Kp=6,Kd=3.7):", ki_critical(6, 3.7), " PI Ki_crit (Kp=6):", ki_critical(6, 0), " marginal omega:", np.sqrt(6 / m))
print("poles Ki=16.8:", np.round(pid_poles(6, 16.8, 3.7), 4), " Ki=20:", np.round(pid_poles(6, 20, 3.7), 4))
print("\n=== W7: metrics of PD Kp=6, Kd=2 (illustration c) ===")
cc = continuous_pid(6, 0, 2.0, t_end=20, n=20001); pm("PD 6/2 continuous", metrics(cc["t"], cc["y"], final=10 - W / 6))
print("\n=== W8: two controller steps by hand (h = 0.01, saturated 0..Tmax) ===")
h = 0.01; Kp, Ki, Kd = 6, 1.5, 3.7
e0 = 10.0; u0 = Kp * e0; u0s = min(u0, Tm); print("k=0: e=10, I=0, D=0, u_unsat=", u0, " u=", f3(u0s))
f = lambda zz, vv, uu, dd: altitude_rhs(zz, vv, uu, dd)
y1 = rk4_plant(f, np.array([0.0, 0.0]), u0s, h, 0.0, lambda t: 0.0); print("after RK4 step: z1=", f"{y1[0]:.6f}", " v1=", f"{y1[1]:.6f}")
a0 = (u0s - W) / m; print("exact-ish check a0=", f3(a0), " v~a0 h=", a0 * h, " z~a0h^2/2=", a0 * h * h / 2)
I1 = e0 * h; e1 = 10 - y1[0]; D1 = -Kd * (y1[0] - 0.0) / h; u1 = Kp * e1 + Ki * I1 + D1
print("k=1: e1=", f"{e1:.6f}", " integral=", I1, " P=", f"{Kp*e1:.5f}", " I=", Ki * I1, " D=", f"{D1:.5f}", " u_unsat=", f"{u1:.4f}", " -> saturated", f3(min(u1, Tm)))
d = simulate_pid(Kp, Ki, Kd, t_end=0.02, h=0.01, umin=0, umax=Tm); print("simulator check:", d["y"][:2], d["u"][:2])
print("\n=== W9: constant disturbances ===")
print("PD sag under -6 N:", f3(6 / 6), "  payload 0.3 kg -> extra weight", f3(0.3 * g), " PD sag", f3(0.3 * g / 6))
dist = lambda t: (-6.0 if 20 <= t < 22 else 0.0) + (-0.3 * g if t >= 32 else 0.0)
for name, G in CONTROLLERS.items():
    d = simulate_pid(**G, t_end=45, h=H, umin=0, umax=Tm, antiwindup=True, dist=dist)
    i = (d["t"] >= 20) & (d["t"] < 32); j = d["t"] >= 32
    print(f"{name:4s} z(19.99)={d['y'][d['t']<20][-1]:.3f}  min in gust window={d['y'][i].min():.3f}  z(45)={d['y'][-1]:.3f}  mean last 3 s={d['y'][d['t']>=42].mean():.3f}")
M, _ = met(BASE, final=10, umin=0, umax=Tm, antiwindup=True, t_end=19.9); pm("App1 PID climb (sat+AW)", M)
for name in ["PD", "PID"]:
    d = simulate_pid(**CONTROLLERS[name], t_end=32, h=H, umin=0, umax=Tm, antiwindup=True, dist=gust(20, 2, -6.0))
    y0 = d["y"][np.searchsorted(d["t"], 19.99)]; seg = d["y"][d["t"] >= 20] - y0
    print(f"gust only {name}: max dip {seg.min():.3f} m at t={d['t'][d['t']>=20][seg.argmin()]:.2f}  final offset {seg[-1]:.4f}")
print("\n=== W10: attitude loop ===")
J, b = ATT["J"], ATT["b"]; so = second_order(0.8, 0.17, m=J, c=b); print({k: round(float(v), 4) for k, v in so.items()})
print("PD offset rad", 0.04 / 0.8, "deg", np.degrees(0.04 / 0.8), "  Ki_crit", ki_critical(0.8, 0.17, m=J, c=b))
th = np.radians(10); dist = lambda t: -0.04 + (0.2 if 4.0 <= t < 4.1 else 0.0)
for name, G in {"P": dict(Kp=0.8, Ki=0, Kd=0), "PD": dict(Kp=0.8, Ki=0, Kd=0.17), "PID": ATT_GAINS}.items():
    d = simulate_pid(**G, r=th, t_end=7, h=H, plant="att", dist=dist)
    deg = np.degrees(d["y"]); fin = 10 - np.degrees(0.04 / G["Kp"]) if G["Ki"] == 0 else 10.0
    k4 = d["t"] < 4.0
    M = metrics(d["t"][k4], deg[k4], r=10, final=fin); pm("att " + name, M)
    after = deg[d["t"] >= 4.0]; print("    peak after gust", round(after.max(), 3), " final", round(deg[-1], 3), " max |torque|", round(np.abs(d["u"]).max(), 4))
print("\n=== W11: Ziegler-Nichols with motor lag ===")
for tau in (0.1, 0.05):
    Ku, wu, Pu = ultimate_gain(tau); print("tau", tau, "Ku", f3(Ku), "wu", f3(wu), "Pu", f3(Pu), {k: round(float(v), 4) for k, v in zn_pid(Ku, Pu).items()})
Ku, wu, Pu = ultimate_gain(0.1); zn = zn_pid(Ku, Pu)
cc = continuous_pid(zn["Kp"], zn["Ki"], zn["Kd"], t_end=60, n=60001, tau_m=0.1); pm("ZN PID with lag", metrics(cc["t"], cc["y"], final=10))
cc = continuous_pid(6, 1.5, 3.7, t_end=60, n=60001, tau_m=0.1); pm("baseline PID with lag", metrics(cc["t"], cc["y"], final=10))
for Kp in (3, 5.1667, 7):
    cc = continuous_pid(Kp, 0, 0, t_end=20, n=2001, tau_m=0.1); print("P-only lag Kp", Kp, "last 5 s range", round(cc["y"][-500:].min(), 2), round(cc["y"][-500:].max(), 2))
print("\n=== W12: design for OS<=5 %, ts<=3 s ===")
zmin = -np.log(0.05) / np.sqrt(np.pi**2 + np.log(0.05)**2); print("zeta_min for 5 %:", f3(zmin), " zeta*wn >= 4/3 -> wn >=", f3(4 / 3 / 0.7))
print("\n=== Sweeps (500 Hz, ideal actuator) ===")
for par, vals in [("Kp", [2, 4, 6, 10, 16]), ("Kd", [0.5, 1.5, 3.7, 7, 12]), ("Ki", [0, 0.5, 1.5, 3, 6])]:
    for v in vals:
        G = dict(BASE); G[par] = v
        fin = R_ALT if G["Ki"] > 0 else R_ALT - W / G["Kp"]
        M, d = met(G, final=fin, t_end=60); pm(f"{par}={v}", M)
print("\n=== Windup ===")
for r in (10.0, 30.0):
    for lab, kw in [("ideal", {}), ("sat", dict(umin=0, umax=Tm)), ("sat+AW", dict(umin=0, umax=Tm, antiwindup=True))]:
        M, d = met(BASE, final=r, r=r, t_end=40, **kw); pm(f"r={r:g} {lab}", M); print("     max integral state", round(np.max(d['I']) / 1.5, 3), " I-term max", round(d['I'].max(), 3))
print("minimum-time climb 10 m bang-bang (no drag):", f3(2 * np.sqrt(10 / g)))
print("\n=== Derivative filter ===")
print("tau_f=0.1 -> cutoff Hz", f3(1 / (2 * np.pi * 0.1)))
for tf in (0.0, 0.1):
    d = simulate_pid(**BASE, t_end=10, h=H, umin=0, umax=Tm, antiwindup=True, noise=0.02, tau_f=tf, seed=4)
    s = d["t"] > 6; print("tau_f", tf, "thrust std after 6 s", round(d["u"][s].std(), 3), " fraction saturated", round(np.mean((d["u"] <= 0) | (d["u"] >= Tm)), 3))
print("\n=== Problem bank ===")
print("B1", f3(2.0 * g)); print("B2 ess", f3(W / 8), "z_inf", f3(10 - W / 8)); print("B3", f3(W / 0.25))
print("B4 e=3.5, P=", 6 * 3.5)
e = np.array([10, 8, 5, 3, 2.0]); hh = 0.5
print("B5 left-rect", hh * e[:-1].sum(), " trapezoid", np.trapezoid(e, dx=hh), " backward diff", (e[-1] - e[-2]) / hh)
so = second_order(6, 1.0); print("B6", so["zeta"], so["OS"])
print("B7 zeta Kd=7", second_order(6, 7)["zeta"])
print("B8 accel", f3((W - 1.6 * g) / 1.6))
so = second_order(10, 4); print("I1", {k: round(float(v), 4) for k, v in so.items()})
print("I2 Kd", f3(2 * 0.8 * np.sqrt(m * 10) - c)); print("I3", f3(ki_critical(8, 0))); print("I4", f3(ki_critical(6, 2)))
print("I5", f3(W / 1.5), f3(W / 3)); print("I6 poles", np.round(pid_poles(6, 1.5, 3.7), 4))
print("I7", f3(0.5 * g / 6))
print("I8 u =", 6 * 6 + 1.5 * 5 - 3.7 * (4.0 - 3.95) / 0.01)
print("A2 omega", np.sqrt(6 / m), "period", 2 * np.pi / np.sqrt(6 / m))
print("A4 Kp", 0.03 * 64, " Kd", 2 * 0.7 * 8 * 0.03 - 0.01)
print("A5 a_max", (Tm - W) / m, " t_min", f3(2 * np.sqrt(10 / g)))
print("A6 approx", (1 - 0.4167 * 0.7 + 2.917 * 0.49) / 2)
print("T6 zeta Kp=16", second_order(16, 3.7)["zeta"], second_order(16, 3.7)["OS"], " Kd for 0.7:", f3(2 * 0.7 * np.sqrt(m * 16) - c))
G = dict(BASE); G["Kd"] = 12; M, _ = met(G, final=10); pm("T3 Kd=12", M)
