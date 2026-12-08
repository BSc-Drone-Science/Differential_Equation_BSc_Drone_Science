"""Tables printed in the manual (observation tables and RK4 hand step)."""
import numpy as np
from scipy.integrate import solve_ivp
from shmlib import GIMBAL, SLUNG, G, shm_exact, rk4, euler, shm_rhs, pendulum_rhs

g = GIMBAL; m = g["m"]; k = g["k_ball"] * g["n_balls"]; w = np.sqrt(k / m)
print("Observation Table 1: gimbal, exact vs RK4 (h = 0.5 ms)")
h = 0.5e-3; tt, Y = rk4(shm_rhs(w), 0, [g["x0"], g["v0"]], h, 200)
for tm in [0, 5, 10, 15, 20, 25, 30, 40, 50, 62.832]:
    t = tm * 1e-3; x, v, a = shm_exact(t, g["x0"], g["v0"], w)
    i = int(round(t / h)); xr = Y[i, 0] if abs(tt[i] - t) < 1e-12 else np.nan
    K = 0.5 * m * v**2 * 1e3; U = 0.5 * k * x**2 * 1e3
    print(f"t={tm:7.3f} ms  x={x*1e3:8.4f} mm  v={v:8.4f}  a={a:9.3f}  K={K:7.3f}  U={U:7.3f}  E={K+U:7.3f}"
          f"  xRK4={xr*1e3 if xr==xr else float('nan'):9.5f}  err={abs(xr-x) if xr==xr else float('nan'):.1e}")
print("\nObservation Table 2: Euler vs RK4 energy, x''+x=0, h = 0.1")
te, Ye = euler(shm_rhs(1.0), 0, [1, 0], 0.1, 1000); tr, Yr = rk4(shm_rhs(1.0), 0, [1, 0], 0.1, 1000)
for n in [10, 50, 100, 200, 500, 1000]:
    print(f"t={n*0.1:6.1f}  E_euler={Ye[n,0]**2+Ye[n,1]**2:12.6f}  E_rk4={Yr[n,0]**2+Yr[n,1]**2:.8f}"
          f"  x_rk4={Yr[n,0]: .6f}  x_exact={np.cos(n*0.1): .6f}")
print("\nObservation Table 3: slung load linear vs nonlinear, L=2, theta0=8 deg")
L = SLUNG["L"]; th0 = np.radians(SLUNG["theta0_deg"]); wp = np.sqrt(G / L)
for d in [5, 8, 15, 30, 45]:
    a0 = np.radians(d)
    s = solve_ivp(pendulum_rhs(G, L), [0, 10], [a0, 0], rtol=1e-12, atol=1e-12, events=lambda t, y: y[1])
    ev = s.t_events[0]; ev = ev[ev > 1e-6]
    T0 = 2 * np.pi / wp
    print(f"theta0={d:3d}  T0={T0:.4f}  T_num={2*ev[0]:.4f}  diff%={100*(2*ev[0]-T0)/T0:.3f}")
