"""Recompute every number quoted in the worked examples, tables and answer key of Practical 7."""
import numpy as np
from scipy.integrate import solve_ivp
from p7lib import *

g = G; m = DRONE["m"]; W = DRONE["W"]; k = DRONE["k"]; c = DRONE["c"]
P = lambda *a: print(*a)
d = np.radians

P("=== drone constants ===")
P(f"m={m} W={W:.4f} k={k:.6f} c={c} Tmax={DRONE['Tmax']:.4f}")

P("\n=== W1 hover ===")
P(f"T_hover={W:.4f} N, per motor={W/4:.4f} N = {W/4/g*1000:.1f} gf; Tmax={2*W:.4f}, per motor max={2*W/4:.4f}")

P("\n=== W2 vacuum climb 1.3 mg, 3.9 s ===")
z, v = vert_vacuum(3.9, 1.3 * W); P(f"a={0.3*g:.4f} v={v:.4f} z={z:.4f}")

P("\n=== W3 linear drag climb 1.3 mg ===")
vinf = 0.3 * W / c; tau = m / c
z, v = vert_linear(3.9, 1.3 * W); P(f"vinf={vinf:.4f} tau={tau} v(3.9)={v:.4f} z(3.9)={z:.4f}")
z, v = vert_linear(20, 1.3 * W); P(f"  v(20)={v:.4f}")

P("\n=== W4 quadratic drag climb 1.3 mg ===")
vt = np.sqrt(0.3 * W / k); a = 0.3 * g
z, v = vert_quad_climb(3.9, 1.3 * W)
P(f"vt={vt:.4f} a={a:.4f} arg={a*3.9/vt:.4f} v(3.9)={v:.4f} z(3.9)={z:.4f}")

P("\n=== W5 descent 0.9 mg ===")
P(f"v_desc_term={np.sqrt(0.1*W/k):.4f}")
z, v = vert_quad_descent(6.6, 0.9 * W); P(f"  from rest 6.6 s: dz={z:.4f} v={v:.4f}")

P("\n=== W6 thrust resolution and trim at 12 deg ===")
th = d(12); T = W / np.cos(th)
P(f"T={T:.4f} Tx={T*np.sin(th):.4f} Tz={T*np.cos(th):.4f} vtrim={trim_speed(12):.4f} TWRneeded={1/np.cos(th):.4f}")
for deg in (5, 10, 12, 15, 20, 25, 30):
    P(f"  trim {deg:2d} deg: v={trim_speed(deg):.3f}  T={W/np.cos(d(deg)):.3f}")

P("\n=== W7 max pitch, max level speed ===")
for twr in (1.2, 1.5, 2.0, 2.5, 3.0):
    P(f"  TWR={twr}: theta_max={np.degrees(np.arccos(1/twr)):.2f} deg, vmax={max_level_speed(twr):.3f} m/s, "
      f"max vertical accel(vac)={(twr-1)*g:.3f}, vt_climb={np.sqrt((twr-1)*W/k):.3f}")

P("\n=== W8 one RK4 step: hover at z=30, pitch 25 deg altitude hold, h=0.5 ===")
th = d(25); T = W / np.cos(th)
f = make_rhs(lambda t: (T, th))
y0 = np.array([0.0, 30.0, 0.0, 0.0]); h = 0.5
k1 = f(0, y0); k2 = f(h/2, y0 + h/2*k1); k3 = f(h/2, y0 + h/2*k2); k4 = f(h, y0 + h*k3)
for n_, kk in zip("1234", (k1, k2, k3, k4)): P(f"  k{n_} = {np.array2string(kk, precision=6)}")
y1 = y0 + h/6*(k1 + 2*k2 + 2*k3 + k4); P(f"  y1 = {np.array2string(y1, precision=6)}")
ye = y0 + h*k1; P(f"  Euler y1 = {ye}")
ex = solve_ivp(f, (0, h), y0, rtol=1e-12, atol=1e-12).y[:, -1]; P(f"  exact y(0.5) = {np.array2string(ex, precision=6)}")
P(f"  g tan25 = {g*np.tan(th):.6f}, k/m={k/m:.6f}")
# analytic: vx = vt tanh(a t / vt), vt=trim
vtr = trim_speed(25); aa = g*np.tan(th)
P(f"  analytic vx(0.5)={vtr*np.tanh(aa*0.5/vtr):.6f}  x(0.5)={vtr**2/aa*np.log(np.cosh(aa*0.5/vtr)):.6f}")

P("\n=== W9 brake from climb ===")
F = 0.3 * W; v0 = 8.91
ts = m/np.sqrt(F*k)*np.arctan(v0*np.sqrt(k/F)); dz = m/(2*k)*np.log(1 + k*v0**2/F)
P(f"sqrt(Fk)={np.sqrt(F*k):.5f} m/sqrt(Fk)={m/np.sqrt(F*k):.4f} v0sqrt(k/F)={v0*np.sqrt(k/F):.4f} "
  f"atan={np.arctan(v0*np.sqrt(k/F)):.4f} ts={ts:.4f} dz={dz:.4f} m/(2k)={m/(2*k):.4f} ln={np.log(1+k*v0**2/F):.4f}")

P("\n=== W10 power-loss ballistic from 60 m, 15 m/s ===")
tf = np.sqrt(2*60/g); P(f"vacuum tf={tf:.4f} range={15*tf:.4f} vz={g*tf:.4f} speed={np.hypot(15, g*tf):.4f}")
off = lambda t: (0.0, 0.0)
tq, Yq = simulate(make_rhs(off), np.array([0, 60, 15.0, 0]), 30, 0.001)
P(f"drag: t={tq[-1]:.3f} x={Yq[-1,0]:.3f} speed before impact={np.hypot(*Yq[-2,2:]):.3f} vt={np.sqrt(W/k):.4f}")

P("\n=== mission (RK4 h=0.01) phase-end table ===")
t, Y = run_mission(h=0.01)
for name, t0, t1, tw, thd in MISSION:
    i = min(np.searchsorted(t, t1 - 1e-9), len(t) - 1)
    Tn = schedule(t0 + 1e-6)[0]
    P(f"  {name:14s} {t0:5.1f}-{t1:5.1f}  T={Tn:7.3f} N ({Tn/W:.3f} W) th={thd:6.1f} | end t={t[i]:6.2f} "
      f"x={Y[i,0]:8.3f} z={Y[i,1]:7.3f} vx={Y[i,2]:7.3f} vz={Y[i,3]:7.3f} speed={np.hypot(Y[i,2],Y[i,3]):.3f}")
P(f"  landing t={t[-1]:.2f} x={Y[-1,0]:.3f}; touchdown speed={np.hypot(*Y[-2,2:]):.3f}; max z={Y[:,1].max():.3f}; "
  f"max speed={np.hypot(Y[:,2],Y[:,3]).max():.3f}; max vz={Y[:,3].max():.3f} min vz={Y[:,3].min():.3f}")
# solve_ivp comparison
f = make_rhs(mission_ctrl())
ev = lambda tt, y: y[1] if tt > 1 else 1.0
ev.terminal = True; ev.direction = -1
s = solve_ivp(f, (0, 60), [0, 0, 0, 0], method="RK45", max_step=0.05, rtol=1e-9, atol=1e-9, events=ev)
P(f"  solve_ivp RK45: touchdown t={s.t_events[0][0]:.3f} x={s.y_events[0][0][0]:.3f} speed="
  f"{np.hypot(*s.y_events[0][0][2:]):.3f} nfev={s.nfev}")
for h in (0.5, 0.2, 0.1, 0.05, 0.01, 0.001):
    tt, YY = run_mission(h=h)
    j = np.searchsorted(tt, 26.6 - 1e-9)
    P(f"  h={h:<6}: landing t={tt[-1]:.3f}, x_land={YY[-1,0]:.4f}, x(26.6)={YY[j,0]:.5f}, z(26.6)={YY[j,1]:.5f}")

P("\n=== vacuum mission (same schedule, no drag) ===")
tv, Yv = run_mission(model="none")
P(f"  landing t={tv[-1]:.2f} x={Yv[-1,0]:.2f} max z={Yv[:,1].max():.2f} max speed={np.hypot(Yv[:,2],Yv[:,3]).max():.2f}")
i = np.searchsorted(tv, 26.6 - 1e-9); P(f"  at end of cruise: x={Yv[i,0]:.2f} vx={Yv[i,2]:.2f} z={Yv[i,1]:.2f}")
i = np.searchsorted(tv, 6.5 - 1e-9); P(f"  at end of climb brake: z={Yv[i,1]:.2f} vz={Yv[i,3]:.2f}")
tl, Yl = run_mission(model="linear")
P(f"  linear-drag mission: landing t={tl[-1]:.2f} x={Yl[-1,0]:.2f} maxz={Yl[:,1].max():.2f} maxspeed={np.hypot(Yl[:,2],Yl[:,3]).max():.2f}")

P("\n=== TWR study: full-throttle vertical climb to 30 m (quadratic drag) ===")
for twr in (1.2, 1.5, 2.0, 2.5, 3.0):
    T = twr * W
    tt = np.linspace(0, 40, 400001); zz, vv = vert_quad_climb(tt, T)
    j = np.searchsorted(zz, 30.0)
    zv = 0.5*(twr-1)*g; P(f"  TWR={twr}: t30_drag={tt[j]:.3f}s v={vv[j]:.3f}, t30_vac={np.sqrt(30/zv):.3f}s, vt={np.sqrt((twr-1)*W/k):.3f}")

P("\n=== wind study (cruise phase only, from x=0 trimmed) ===")
for wx in (-5.0, 0.0, 5.0):
    wind = lambda tt, wx=wx: (wx, 0.0)
    tw_, Yw = run_mission(wind=wind)
    P(f"  wind {wx:+.0f} m/s: landing t={tw_[-1]:.2f} x={Yw[-1,0]:.2f} z_max={Yw[:,1].max():.2f}")
gust = lambda tt: (0.0, 3.0 if 15 <= tt < 18 else 0.0)
tg, Yg = run_mission(wind=gust)
i = np.searchsorted(tg, 18.0); P(f"  updraft 3 m/s 15-18 s: z(18)={Yg[i,1]:.3f}, z(26.6)={Yg[np.searchsorted(tg,26.6-1e-9),1]:.3f}, land x={Yg[-1,0]:.2f} t={tg[-1]:.2f}")

P("\n=== Problem bank ===")
P(f"B1 T={2.2*g:.4f} per motor={2.2*g/4:.4f}")
P(f"B2 TWR={25/(1.2*g):.4f} amax={(25-1.2*g)/1.2:.4f}")
P(f"B3 Tx={20*np.sin(d(15)):.4f} Tz={20*np.cos(d(15)):.4f}")
P(f"B4 a={0.2*g:.4f} v={0.2*g*4:.4f} z={0.5*0.2*g*16:.4f}")
a = 0.2*g; tB5 = np.sqrt(2*10/a); P(f"B5 a={a:.4f} t={tB5:.4f} v={a*tB5:.4f}")
P(f"B6 T={W/np.cos(d(20)):.4f} Tx={W*np.tan(d(20)):.4f}")
P(f"B7 vx={12*np.cos(d(30)):.4f} vz={12*np.sin(d(30)):.4f}")
P(f"B8 F={16-W:.4f} a={(16-W)/m:.4f}")
mI, cI = 1.2, 0.3; WI = mI*g; vinf = 0.25*WI/cI; tau = mI/cI
P(f"I1 vinf={vinf:.4f} tau={tau:.4f} v5={vinf*(1-np.exp(-5/tau)):.4f} z5={vinf*(5-tau*(1-np.exp(-5/tau))):.4f}")
vt = np.sqrt(0.4*W/0.03); a = 0.4*g; P(f"I2 vt={vt:.4f} a={a:.4f} t90={vt/a*np.arctanh(0.9):.4f}")
P("I3 " + ", ".join(f"{dd}:{trim_speed(dd):.3f}" for dd in (10, 15, 20)))
th = d(10); T = W/np.cos(th); y = np.array([0, 10, 5.0, 0]); fI = make_rhs(lambda t: (T, th))
dy = fI(0, y); P(f"I5 T={T:.4f} f={dy} y1={y+0.1*dy}  Tx={T*np.sin(th):.4f} D={k*25:.6f}")
P(f"I7 v={np.sqrt(0.05*W/k):.4f}")
P(f"I8 thmax={np.degrees(np.arccos(1/1.5)):.4f} vmax={max_level_speed(1.5):.4f}")
F = 0.3*W; v0 = 10.0
P(f"A1 ts={m/np.sqrt(F*k)*np.arctan(v0*np.sqrt(k/F)):.4f} dz={m/(2*k)*np.log(1+k*v0**2/F):.4f}")
z5, v5 = vert_quad_climb(5.0, 1.3*W); P(f"A2 z5={z5:.4f} v5={v5:.4f}")
tA = np.sqrt(2*50/g); P(f"A3 t={tA:.4f} R={12*tA:.4f} vz={g*tA:.4f} speed={np.hypot(12, g*tA):.4f} angle={np.degrees(np.arctan(g*tA/12)):.2f}")
va = trim_speed(12); P(f"A4 air={va:.4f} head gs={va-4:.4f} t={150/(va-4):.4f}; tail gs={va+4:.4f} t={150/(va+4):.4f}")
P(f"A5 predicted {3.2e-6/16:.3e}")
th = d(15); vxi = W*np.tan(th)/c; P(f"A6 vxinf={vxi:.4f} tau={m/c} vx10={vxi*(1-np.exp(-10*c/m)):.4f} x10={vxi*(10-m/c*(1-np.exp(-10*c/m))):.4f}")
P(f"M2 mmax={DRONE['Tmax']/(1.6*g):.4f} payload={DRONE['Tmax']/(1.6*g)-m:.4f}")
v35 = trim_speed(35); P(f"M3 v35={v35:.4f} T={W/np.cos(d(35)):.4f} t500={500/v35:.4f}")
tanth = k*16**2/W; P(f"M4 tan={tanth:.5f} th={np.degrees(np.arctan(tanth)):.3f} T={W/np.cos(np.arctan(tanth)):.4f} TWR={1/np.cos(np.arctan(tanth)):.4f}")
# M1: re-tune for 300 m at 40 m
from scipy.optimize import brentq
def run(y0, T, thd, dur):
    th = d(thd)
    def ff(t, y):
        Dx, Dz = drag(y[2], y[3]); return [y[2], y[3], (T*np.sin(th)-Dx)/m, (T*np.cos(th)-m*g-Dz)/m]
    return np.array(y0, float) if dur <= 0 else solve_ivp(ff, (0, dur), y0, rtol=1e-11, atol=1e-11).y[:, -1]
y0 = np.zeros(4)
def t2_of(t1):
    y1 = run(y0, 1.3*W, 0, t1); return brentq(lambda s: run(y1, 0.7*W, 0, s)[3], 0.01, 20)
def ztop(t1):
    y1 = run(y0, 1.3*W, 0, t1); return run(y1, 0.7*W, 0, t2_of(t1))[1] - 40
t1 = brentq(ztop, 1, 10); t2 = t2_of(t1); y = run(run(y0, 1.3*W, 0, t1), 0.7*W, 0, t2)
TA = W/np.cos(d(25)); TC = W/np.cos(d(12))
t3 = brentq(lambda s: run(y, TA, 25, s)[2] - trim_speed(12), 0.1, 20); y = run(y, TA, 25, t3)
def tb_of(yc): return brentq(lambda s: run(yc, TA, -25, s)[2], 0.1, 20)
def xend(tc):
    yc = run(y, TC, 12, tc); return run(yc, TA, -25, tb_of(yc))[0] - 300
t4 = brentq(xend, 1, 60); yc = run(y, TC, 12, t4); t5 = tb_of(yc); y = run(yc, TA, -25, t5)
P(f"M1 climb {t1:.2f} brake {t2:.2f} accel {t3:.2f} cruise {t4:.2f} brake {t5:.2f} -> state {y}")

P("\n=== extra worked-example checks ===")
v0 = 8.9143; F = 0.3 * W
P(f"W9 (v0=8.914): ts={m/np.sqrt(F*k)*np.arctan(v0*np.sqrt(k/F)):.4f} dz={m/(2*k)*np.log(1+k*v0**2/F):.4f}")
v25 = trim_speed(25); a = g*np.tan(d(25)); u = np.arctanh(trim_speed(12)/v25)
P(f"W10 t={v25/a*u:.4f} x={v25**2/a*np.log(np.cosh(u)):.4f}")
P(f"W12 head t={200/(trim_speed(12)-5):.3f} tail t={200/(trim_speed(12)+5):.3f} calm t={200/trim_speed(12):.3f} "
  f"hover pitch={np.degrees(np.arctan(k*25/W)):.3f} T={W/np.cos(np.arctan(k*25/W)):.4f}")
M1 = [("c", 0, 4.7, 1.3, 0), ("b", 4.7, 7.5, 0.7, 0), ("a", 7.5, 10.2, None, 25), ("cr", 10.2, 37.5, None, 12),
      ("br", 37.5, 39.4, None, -25), ("h", 39.4, 49.4, 1.0, 0)]
t, Y = run_mission(mission=M1, h=0.01); P(f"M1 rounded schedule, state after hover: {np.array2string(Y[-1], precision=3)}")

def closed_loop(Kp=1.5, Kd=2.0, Kx=0.15, Kv=0.3, wx=-5.0):
    zref, xref, h = 30.0, 200.0, 0.01; y = np.zeros(4); last = y
    def ctrl(t, y):
        x, z, vx, vz = y
        th = 0.0 if t < 6.5 else np.clip(Kx*(xref - x) - Kv*vx, -d(25), d(25))
        zr = zref if t < 45 else max(0.0, zref - 1.0*(t - 45)) - 0.5
        return np.clip(W/np.cos(th) + Kp*(zr - z) - Kd*vz, 0, DRONE["Tmax"]), th
    f = make_rhs(lambda t: (0, 0), wind=lambda t: (wx, 0.0))
    for i in range(12000):
        tt = i*h; y = rk4_step(f, tt, y, h, ctrl(tt, y))
        if y[1] < 0 and tt > 2: return tt, y[0], np.hypot(*last[2:])
        y[1] = max(y[1], 0); last = y.copy()
P("M5 headwind (t, x_land, v_td) =", closed_loop()); P("M5 calm =", closed_loop(wx=0.0))
