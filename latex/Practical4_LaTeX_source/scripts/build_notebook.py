"""Build the Colab notebook for Practical 4 (Damped Oscillations) with nbformat."""
import sys
import nbformat as nbf

out = sys.argv[1] if len(sys.argv) > 1 else "Practical4_Damped_Oscillations_UAV.ipynb"
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================================
md(r"""
# Practical 4: Damped Oscillations
### Underdamped, Critically Damped and Overdamped Systems & Application to UAV Stability Analysis

| | |
|---|---|
| **Course** | B.Sc. Drone Science, Semester IV (Minor-6: Practical) |
| **Subject** | BDSFP4P02: Differential Equations |
| **Course Instructor** | Amogh Lanjewar |
| **Tools** | Python 3 · NumPy · SciPy · SymPy · Matplotlib (all pre-installed on Google Colab) |

---

## Aim
1. To formulate the **damped harmonic oscillator** $m\ddot x + c\dot x + kx = 0$, write it in canonical form with the **damping ratio** $\zeta$ and **natural frequency** $\omega_n$, and **classify** it as underdamped, critically damped or overdamped.
2. To solve all three regimes **analytically** (closed form and SymPy) and **numerically** (hand-written RK4 and SciPy `solve_ivp`), and to verify one against the other.
3. To simulate a **UAV's pitch-angle recovery after a 15° wind gust** for underdamped, critically damped and overdamped tunings, and to plot **angle vs time, angular velocity vs time, decay envelopes and phase portraits**.
4. To apply the results to a **landing-gear shock absorber**, a **camera-gimbal derivative gain**, and the **identification of $\zeta$** from a decaying record.

> **How to use this notebook:** run the cells from top to bottom with **Shift + Enter** (or *Runtime → Run all*). Read each text cell before the code cell below it. Every line of code is commented. Nothing needs to be installed.
>
> **About the numbers:** the drone parameters ($J = 0.030$ kg m², $k = 1.08$ N m/rad, …) are **illustrative example values** representative of a small quadcopter, not measurements of a particular aircraft. The roll record in Section 12 is **synthetic** (generated from the model plus random noise).
""")

md(r"""
## 1. Theory Summary

### 1.1 The equation
A mass $m$ (or a moment of inertia $J$) on a spring $k$ with a viscous damper $c$ obeys Newton's second law

$$m\ddot x = -kx - c\dot x \quad\Longrightarrow\quad m\ddot x + c\dot x + kx = 0 .$$

For a **UAV pitch axis** under PD attitude control the restoring torque is $-K_p\theta$ (a torsional *spring*) and the damping torque is $-K_d\dot\theta$ (a torsional *damper*):
$J\ddot\theta + K_d\dot\theta + K_p\theta = 0$.

### 1.2 Canonical form
Dividing by $m$ and defining

$$\omega_n=\sqrt{\frac{k}{m}},\qquad c_c = 2\sqrt{km},\qquad \zeta=\frac{c}{c_c}=\frac{c}{2\sqrt{km}}$$

gives

$$\boxed{\ddot x + 2\zeta\omega_n\dot x + \omega_n^2 x = 0}$$

### 1.3 Characteristic equation
Trying $x = e^{rt}$ gives $mr^2 + cr + k = 0$, so

$$r_{1,2} = \frac{-c\pm\sqrt{c^2-4mk}}{2m} = -\zeta\omega_n \pm \omega_n\sqrt{\zeta^2-1}.$$

### 1.4 The three solutions (with $x(0)=x_0$, $\dot x(0)=v_0$)
* **Underdamped** ($0<\zeta<1$): $\omega_d=\omega_n\sqrt{1-\zeta^2}$,
  $$x(t)=e^{-\zeta\omega_n t}\left[x_0\cos\omega_d t+\frac{v_0+\zeta\omega_n x_0}{\omega_d}\sin\omega_d t\right]$$
  Decay envelope $\pm A e^{-\zeta\omega_n t}$; logarithmic decrement $\delta=\ln(x_1/x_2)=2\pi\zeta/\sqrt{1-\zeta^2}$.
* **Critically damped** ($\zeta=1$): double root $r=-\omega_n$,
  $$x(t)=\left[x_0+(v_0+\omega_n x_0)\,t\right]e^{-\omega_n t}$$
  the **fastest return to equilibrium without oscillation**.
* **Overdamped** ($\zeta>1$): two negative real roots $r_1$ (slow) and $r_2$ (fast),
  $$x(t)=C_1e^{r_1t}+C_2e^{r_2t},\qquad C_1=\frac{v_0-r_2x_0}{r_1-r_2},\quad C_2=\frac{r_1x_0-v_0}{r_1-r_2}$$
  a **sluggish** exponential return.

### 1.5 Energy, Q-factor and poles
* Energy $E=\tfrac12 m\dot x^2+\tfrac12 kx^2$ decreases at the rate $\dfrac{dE}{dt}=-c\dot x^2\le 0$.
* Quality factor $Q = 1/(2\zeta)$: a high-$Q$ system rings for many cycles.
* The roots are the **poles** in the $s$-plane: $|s|=\omega_n$, $\cos\beta=\zeta$, and the system is **stable** when every pole has $\mathrm{Re}\,s<0$ (i.e. $c>0$).
""")

md(r"""
## 2. Regime Classification Rules

| Condition on $(m,c,k)$ | Discriminant $\Delta=c^2-4mk$ | Damping ratio | Roots | Regime | Behaviour |
|---|---|---|---|---|---|
| $c=0$ | $<0$ | $\zeta=0$ | $\pm i\omega_n$ | undamped | constant-amplitude SHM |
| $c<2\sqrt{km}$ | $<0$ | $0<\zeta<1$ | $-\zeta\omega_n\pm i\omega_d$ | **underdamped** | decaying oscillation, overshoot |
| $c=2\sqrt{km}$ | $=0$ | $\zeta=1$ | $-\omega_n$ (double) | **critically damped** | fastest return, no oscillation |
| $c>2\sqrt{km}$ | $>0$ | $\zeta>1$ | two negative reals | **overdamped** | slow return, no oscillation |

> ⚠️ On a computer $c^2-4mk$ is almost never *exactly* zero, so we treat the system as critically damped when $|\zeta-1|<10^{-9}$.
""")

md(r"""
## 3. Algorithm and Flowchart

**Input:** $m$ (or $J$), $c$, $k$, $x_0$, $v_0$, end time $t_{end}$, step $h$.
**Output:** regime, $x(t)$, $v(t)$, performance measures, plots, numerical error.

1. Compute $\omega_n=\sqrt{k/m}$, $c_c=2\sqrt{km}$, $\zeta=c/c_c$, $\Delta=c^2-4mk$.
2. **Classify:** if $|\zeta-1|<\varepsilon$ → critically damped; else if $\zeta<1$ → underdamped; else → overdamped.
3. **Closed form:** evaluate the matching formula of Section 1.4 and its derivative on the grid $t_n=nh$.
4. **Measures:** underdamped: $\omega_d$, $T_d$, $\delta$, $Q$, peak time $t_p=\pi/\omega_d$, overshoot $e^{-\pi\zeta/\sqrt{1-\zeta^2}}$, envelope; all: 2 % settling time.
5. **Numerical solution:** write $\mathbf y=(x,v)$, $\mathbf y'=(v,\,-2\zeta\omega_n v-\omega_n^2x)$; march **RK4**; cross-check with `solve_ivp`.
6. **Energy:** $E_n=\tfrac12 mv_n^2+\tfrac12 kx_n^2$; check that it never increases.
7. **Verification:** $\max_n|x_n-x(t_n)|$ must be tiny (order $h^4$).
8. **Plots:** $x$ vs $t$ with envelope and 2 % band; $v$ vs $t$; phase portrait $v$ vs $x$.
9. Interpret and compare the regimes. Stop.

The flowchart is drawn by the code cell after the set-up cell.
""")

code(r"""
# ---------------------------------------------------------------------------------
# Set-up: import the libraries (all pre-installed on Google Colab)
# ---------------------------------------------------------------------------------
import numpy as np                       # arrays and maths
import matplotlib.pyplot as plt          # plotting
import sympy as sp                       # symbolic algebra (exact solutions)
from scipy.integrate import solve_ivp    # SciPy's adaptive ODE solver (for cross-checks)
from scipy.signal import find_peaks      # peak detection (logarithmic decrement)
from scipy.optimize import minimize_scalar  # 1-D minimisation (landing-gear design)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 2.0, "font.size": 11})
# one colour per regime, used in every plot of this notebook
COL = {"underdamped": "#c0392b", "critically damped": "#2e8b57", "overdamped": "#6c3483"}
print("NumPy", np.__version__, "| SymPy", sp.__version__)
""")

code(r"""
# ---------------------------------------------------------------------------------
# Draw the classification flowchart (pure Matplotlib, no extra packages needed)
# ---------------------------------------------------------------------------------
from matplotlib.patches import FancyBboxPatch, Polygon

fig, ax = plt.subplots(figsize=(11, 8.6))
ax.set_xlim(0, 11); ax.set_ylim(0, 10); ax.axis("off")

def box(x, y, text, fc="white", ec="#0f7c8c", w=3.6, h=0.75, fs=10):
    # rounded rectangle centred at (x, y) with text inside
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.05",
                                fc=fc, ec=ec, lw=1.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)

def diamond(x, y, text, w=2.6, h=1.1):
    # decision diamond centred at (x, y)
    ax.add_patch(Polygon([(x, y + h/2), (x + w/2, y), (x, y - h/2), (x - w/2, y)],
                         fc="#fdf2e9", ec="#e07a1f", lw=1.8))
    ax.text(x, y, text, ha="center", va="center", fontsize=10)

def arrow(p, q, label="", side="right"):
    # straight arrow from p to q with an optional label
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color="#12355b", lw=1.6))
    if label:
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        ax.text(mx + (0.12 if side == "right" else -0.12), my + 0.12, label, fontsize=10,
                ha="left" if side == "right" else "right")

box(5.5, 9.6, "Start", fc="#12355b", ec="#12355b", w=1.6, h=0.5); ax.texts[-1].set_color("white")
box(5.5, 8.8, "Input  m, c, k, x0, v0", fc="#eef4fa", ec="#12355b")
box(5.5, 7.9, r"$\omega_n=\sqrt{k/m},\ \ \zeta=c/(2\sqrt{km}),\ \ \Delta=c^2-4mk$", w=5.6)
diamond(5.5, 6.75, r"$\Delta<0$ ?  ($\zeta<1$)")
diamond(5.5, 5.1, r"$\Delta=0$ ?  ($\zeta=1$)")
box(1.9, 5.9, "UNDERDAMPED\n" + r"$\omega_d=\omega_n\sqrt{1-\zeta^2}$" + "\n" +
    r"$x=e^{-\zeta\omega_n t}[x_0\cos\omega_d t+\frac{v_0+\zeta\omega_n x_0}{\omega_d}\sin\omega_d t]$",
    fc="#fdedec", ec="#c0392b", w=3.7, h=1.35, fs=9)
box(9.1, 5.1, "OVERDAMPED\n" + r"$r_{1,2}=-\zeta\omega_n\pm\omega_n\sqrt{\zeta^2-1}$" + "\n" +
    r"$x=C_1e^{r_1t}+C_2e^{r_2t}$", fc="#f4ecf7", ec="#6c3483", w=3.6, h=1.35, fs=9)
box(5.5, 3.6, "CRITICALLY DAMPED\n" + r"$x=[x_0+(v_0+\omega_n x_0)t]\,e^{-\omega_n t}$",
    fc="#eafaf1", ec="#2e8b57", w=4.2, h=1.0, fs=9)
box(5.5, 2.4, "Evaluate x(t), v(t); energy; settling time", w=5.0)
box(5.5, 1.55, "Verify: RK4 / solve_ivp vs exact", w=4.2)
box(5.5, 0.75, "Plot x, v, envelope, phase portrait", fc="#eef4fa", ec="#12355b", w=4.6)
arrow((5.5, 9.35), (5.5, 9.18)); arrow((5.5, 8.42), (5.5, 8.28)); arrow((5.5, 7.52), (5.5, 7.3))
arrow((4.2, 6.75), (1.9, 6.6), "Yes", side="left")
arrow((5.5, 6.2), (5.5, 5.65), "No")
arrow((6.8, 5.1), (7.3, 5.1), "No (Δ>0)")
arrow((5.5, 4.55), (5.5, 4.1), "Yes")
arrow((1.9, 5.22), (3.0, 2.6)); arrow((9.1, 4.42), (8.0, 2.6)); arrow((5.5, 3.1), (5.5, 2.78))
arrow((5.5, 2.02), (5.5, 1.92)); arrow((5.5, 1.18), (5.5, 1.13))
ax.set_title("Flowchart: classify the damping regime from (m, c, k) and compute the solution",
             fontsize=12, color="#12355b")
plt.show()
""")

md(r"""
## 4. Helper Functions (used in every section)
The next cell defines, once, the functions that the rest of the notebook calls:
`classify` (Step 1–2 of the algorithm), `exact` (Step 3), `rk4` and `damped_rhs` (Step 5), and `settling_time` (Step 4).
""")

code(r"""
# ---------------------------------------------------------------------------------
# 4.1 Classification: (m, c, k) -> omega_n, zeta, discriminant, regime
# ---------------------------------------------------------------------------------
def classify(m, c, k, tol=1e-9):
    wn = np.sqrt(k / m)                  # natural angular frequency (rad/s)
    zeta = c / (2.0 * np.sqrt(k * m))    # damping ratio (dimensionless)
    disc = c**2 - 4.0 * m * k            # discriminant of m r^2 + c r + k = 0
    if abs(zeta - 1.0) < tol:            # treat "almost exactly 1" as critical
        regime = "critically damped"
    elif zeta < 1.0:
        regime = "underdamped"
    else:
        regime = "overdamped"
    return wn, zeta, disc, regime


# ---------------------------------------------------------------------------------
# 4.2 Closed-form solution x(t) and velocity v(t) for each regime
# ---------------------------------------------------------------------------------
def exact(t, wn, zeta, x0, v0):
    t = np.asarray(t, dtype=float)
    if abs(zeta - 1.0) < 1e-9:                        # ---- critically damped
        B = v0 + wn * x0                              # coefficient of t
        x = (x0 + B * t) * np.exp(-wn * t)
        v = (B - wn * (x0 + B * t)) * np.exp(-wn * t)
    elif zeta < 1.0:                                  # ---- underdamped
        wd = wn * np.sqrt(1.0 - zeta**2)              # damped frequency
        s = zeta * wn                                 # decay rate of the envelope
        B = (v0 + s * x0) / wd                        # sine coefficient (NOT v0/wd!)
        e = np.exp(-s * t)
        x = e * (x0 * np.cos(wd * t) + B * np.sin(wd * t))
        v = e * ((-s * x0 + wd * B) * np.cos(wd * t) + (-s * B - wd * x0) * np.sin(wd * t))
    else:                                             # ---- overdamped
        q = wn * np.sqrt(zeta**2 - 1.0)
        r1, r2 = -zeta * wn + q, -zeta * wn - q       # slow and fast roots
        C1 = (v0 - r2 * x0) / (r1 - r2)
        C2 = (r1 * x0 - v0) / (r1 - r2)
        x = C1 * np.exp(r1 * t) + C2 * np.exp(r2 * t)
        v = C1 * r1 * np.exp(r1 * t) + C2 * r2 * np.exp(r2 * t)
    return x, v


# ---------------------------------------------------------------------------------
# 4.3 First-order system and a hand-written RK4 solver (from Practical 2)
# ---------------------------------------------------------------------------------
def damped_rhs(t, y, wn, zeta):
    x, v = y                                          # state = (position, velocity)
    return np.array([v, -2.0 * zeta * wn * v - wn**2 * x])

def rk4(f, y0, t_end, h, *args):
    n = int(round(t_end / h))                         # number of steps
    t = np.linspace(0.0, n * h, n + 1)
    y = np.zeros((n + 1, len(y0))); y[0] = y0
    for i in range(n):
        k1 = f(t[i],         y[i],              *args)
        k2 = f(t[i] + h / 2, y[i] + h / 2 * k1, *args)
        k3 = f(t[i] + h / 2, y[i] + h / 2 * k2, *args)
        k4 = f(t[i] + h,     y[i] + h * k3,     *args)
        y[i + 1] = y[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y


# ---------------------------------------------------------------------------------
# 4.4 2 % settling time: last time |x| is outside the band, linearly interpolated
# ---------------------------------------------------------------------------------
def settling_time(t, x, x_ref, band=0.02):
    out = np.where(np.abs(x) > band * abs(x_ref))[0]
    if len(out) == 0:
        return 0.0
    i = out[-1]
    if i + 1 >= len(t):
        return np.nan                                 # never settled inside the window
    y0, y1 = abs(x[i]) - band * abs(x_ref), abs(x[i + 1]) - band * abs(x_ref)
    return t[i] + (t[i + 1] - t[i]) * y0 / (y0 - y1)

print("helper functions defined")
""")

md(r"""
## 5. Analytical Solutions with SymPy
SymPy's `dsolve` solves $\ddot x + c\dot x + 9x = 0$ ($m=1$, $k=9$, so $c_c=6$) for $c=2$ (under), $c=6$ (critical) and $c=10$ (over), with $x(0)=1$, $\dot x(0)=0$. Each answer is then **verified by substitution**.
""")

code(r"""
# ---------------------------------------------------------------------------------
# 5.1 Symbolic solution of all three regimes, verified by substitution
# ---------------------------------------------------------------------------------
t = sp.symbols("t", real=True)
x = sp.Function("x")
sym_solutions = {}
for c in (2, 6, 10):
    ode = sp.Eq(x(t).diff(t, 2) + c * x(t).diff(t) + 9 * x(t), 0)       # m = 1, k = 9
    roots = sp.roots(sp.Symbol("r")**2 + c * sp.Symbol("r") + 9)         # characteristic roots
    sol = sp.dsolve(ode, x(t), ics={x(0): 1, x(t).diff(t).subs(t, 0): 0})
    expr = sp.simplify(sol.rhs)
    # substitute back: residual of the ODE and both initial conditions must be 0
    residual = sp.simplify(expr.diff(t, 2) + c * expr.diff(t) + 9 * expr)
    ic_ok = sp.simplify(expr.subs(t, 0) - 1) == 0 and sp.simplify(expr.diff(t).subs(t, 0)) == 0
    _, z, disc, reg = classify(1, c, 9)
    print(f"c = {c:2d}  zeta = {z:.3f}  Delta = {disc:4.0f}  {reg:18s} roots {list(roots)}")
    print(f"        x(t) = {expr}")
    print(f"        residual = {residual},  initial conditions satisfied: {ic_ok}\n")
    assert residual == 0 and ic_ok
    sym_solutions[c] = expr
""")

code(r"""
# ---------------------------------------------------------------------------------
# 5.2 Plot the three symbolic solutions together
# ---------------------------------------------------------------------------------
tt = np.linspace(0, 6, 600)
plt.figure(figsize=(9, 4))
for c, reg in [(2, "underdamped"), (6, "critically damped"), (10, "overdamped")]:
    f = sp.lambdify(t, sym_solutions[c], "numpy")            # turn SymPy expression into a function
    plt.plot(tt, f(tt), color=COL[reg], label=f"c = {c}: {reg}")
plt.axhline(0, color="grey", lw=0.8)
plt.xlabel("t (s)"); plt.ylabel("x(t)"); plt.legend()
plt.title("x'' + c x' + 9x = 0,  x(0)=1, x'(0)=0  (critical damping c_c = 6)")
plt.show()
""")

md(r"""
## 6. Drone Example: UAV Pitch Recovery after a 15° Wind Gust
A small quadcopter hovers. A gust tips it **15° nose-up** and dies away, leaving $\theta_0 = 15°$, $\dot\theta_0 = 0$. The attitude loop then acts alone:

$$J\ddot\theta + c\dot\theta + k\theta = 0,\qquad J = 0.030\ \text{kg m}^2,\quad k = 1.08\ \text{N m/rad}\ \ (\omega_n = 6\ \text{rad/s}).$$

We compare three damping coefficients (three derivative gains): $\zeta = 0.2$ (underdamped), $\zeta = 1$ (critically damped) and $\zeta = 2$ (overdamped). *(Illustrative parameter values.)*
""")

code(r"""
# ---------------------------------------------------------------------------------
# 6.1 Parameters, classification and key numbers for the three tunings
# ---------------------------------------------------------------------------------
J, k = 0.030, 1.08                       # pitch inertia (kg m^2) and attitude stiffness (N m/rad)
theta0 = np.radians(15.0)                # 15-degree gust, converted to radians!
rate0 = 0.0                              # released from rest
ZETAS = [0.2, 1.0, 2.0]                  # the three designs
t = np.linspace(0, 4, 4001)              # 4 s of simulation, 1 ms resolution

cases = []
print(f"{'zeta':>5} {'c (N m s/rad)':>14} {'regime':>18} {'roots (1/s)':>28} {'t_s 2% (s)':>11}")
for z_target in ZETAS:
    c = 2 * z_target * np.sqrt(k * J)                     # damping that gives this zeta
    wn, z, disc, reg = classify(J, c, k)
    th, q = exact(t, wn, z, theta0, rate0)                # angle (rad) and rate (rad/s)
    ts = settling_time(t, th, theta0)                     # 2 % settling time
    roots = np.roots([J, c, k])
    cases.append(dict(zeta=z, c=c, wn=wn, regime=reg, th=th, q=q, ts=ts))
    print(f"{z:5.1f} {c:14.3f} {reg:>18} {str(np.round(roots, 3)):>28} {ts:11.3f}")

wn = cases[0]["wn"]
zu = 0.2; wd = wn * np.sqrt(1 - zu**2)
print(f"\nomega_n = {wn:.3f} rad/s,  underdamped omega_d = {wd:.4f} rad/s, T_d = {2*np.pi/wd:.4f} s")
print(f"first nose-down extreme: {-15*np.exp(-np.pi*zu/np.sqrt(1-zu**2)):.3f} deg at t = {np.pi/wd:.4f} s")
""")

code(r"""
# ---------------------------------------------------------------------------------
# 6.2 Pitch ANGLE vs time for the three regimes, with the decay envelope and 2 % band
# ---------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 4.8))
for cs in cases:
    ax.plot(t, np.degrees(cs["th"]), color=COL[cs["regime"]],
            label=f"{cs['regime']} (zeta = {cs['zeta']:g}),  t_s = {cs['ts']:.2f} s")
    ax.axvline(cs["ts"], color=COL[cs["regime"]], ls=":", lw=1)
# decay envelope of the underdamped case: +/- A exp(-zeta wn t), A = theta0 / sqrt(1 - zeta^2)
A = 15.0 / np.sqrt(1 - 0.2**2)
env = A * np.exp(-0.2 * wn * t)
ax.plot(t, env, "--", color=COL["underdamped"], lw=1.2, alpha=0.7, label="decay envelope")
ax.plot(t, -env, "--", color=COL["underdamped"], lw=1.2, alpha=0.7)
ax.axhspan(-0.3, 0.3, color="green", alpha=0.12, label="2 % band (±0.3°)")
ax.axhline(0, color="grey", lw=0.8)
ax.set_ylim(-10, 16); ax.set_xlabel("time t (s)"); ax.set_ylabel("pitch angle θ (deg)")
ax.set_title("UAV pitch recovery after a 15° gust"); ax.legend(fontsize=9)
plt.show()
""")

code(r"""
# ---------------------------------------------------------------------------------
# 6.3 Pitch RATE (angular velocity) vs time
# ---------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 4))
for cs in cases:
    ax.plot(t, np.degrees(cs["q"]), color=COL[cs["regime"]], label=cs["regime"])
    i = np.argmax(np.abs(cs["q"]))                          # largest |rate|
    ax.plot(t[i], np.degrees(cs["q"][i]), "o", color=COL[cs["regime"]])
    print(f"{cs['regime']:>18}: peak |rate| = {np.degrees(abs(cs['q'][i])):6.2f} deg/s at t = {t[i]:.3f} s")
ax.axhline(0, color="grey", lw=0.8)
ax.set_xlabel("time t (s)"); ax.set_ylabel("pitch rate dθ/dt (deg/s)")
ax.set_title("Angular velocity during the recovery"); ax.legend()
plt.show()
""")

code(r"""
# ---------------------------------------------------------------------------------
# 6.4 Decay envelope and logarithmic decrement of the underdamped case
# ---------------------------------------------------------------------------------
th_u = np.degrees(cases[0]["th"])
pk, _ = find_peaks(th_u)                                    # positive peaks after t = 0
tp = np.r_[0.0, t[pk]]; xp = np.r_[15.0, th_u[pk]]          # include the release point (a peak)
delta_meas = np.log(xp[0] / xp[1])                          # log decrement from first two peaks
zeta_meas = delta_meas / np.sqrt(4 * np.pi**2 + delta_meas**2)
print("peak times (s):", np.round(tp[:4], 4), " peak values (deg):", np.round(xp[:4], 4))
print(f"delta = ln(x1/x2) = {delta_meas:.4f}   (theory 2*pi*zeta/sqrt(1-zeta^2) = {2*np.pi*0.2/np.sqrt(0.96):.4f})")
print(f"zeta recovered    = {zeta_meas:.4f}   (true value 0.2)")
assert abs(zeta_meas - 0.2) < 1e-3

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t, th_u, color=COL["underdamped"], label="θ(t), ζ = 0.2")
ax.plot(t, env, "--", color="grey", label=r"envelope $\pm A e^{-\zeta\omega_n t}$"); ax.plot(t, -env, "--", color="grey")
ax.plot(tp[:4], xp[:4], "ko", label="successive peaks")
ax.set_xlim(0, 4); ax.set_xlabel("time t (s)"); ax.set_ylabel("pitch θ (deg)")
ax.set_title(f"Decay envelope: δ = {delta_meas:.3f}, ζ = {zeta_meas:.3f}"); ax.legend()
plt.show()
""")

code(r"""
# ---------------------------------------------------------------------------------
# 6.5 Phase portraits (rate vs angle): spiral vs nodes
# ---------------------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(14, 4.3))
TH, Q = np.meshgrid(np.linspace(-16, 16, 25), np.linspace(-75, 75, 25))   # grid in deg, deg/s
for ax, cs in zip(axs, cases):
    z = cs["zeta"]
    # flow field of the linear system, written in degrees (the equation is linear, so units scale)
    dTH, dQ = Q, -2 * z * wn * Q - wn**2 * TH
    ax.streamplot(TH, Q, dTH, dQ, color="#c8d1da", density=0.9, linewidth=0.8)
    tl = np.linspace(0, 8, 8001)
    th, q = exact(tl, wn, z, theta0, 0.0)
    ax.plot(np.degrees(th), np.degrees(q), color=COL[cs["regime"]], lw=2.4)
    ax.plot(15, 0, "ko"); ax.plot(0, 0, "k*", ms=12)
    ax.set_xlim(-16, 16); ax.set_ylim(-75, 75)
    ax.set_xlabel("θ (deg)"); ax.set_title(f"{cs['regime']}, ζ = {z:g}")
axs[0].set_ylabel("dθ/dt (deg/s)")
plt.suptitle("Phase portraits: stable spiral (ζ<1), degenerate node (ζ=1), node (ζ>1)")
plt.tight_layout(); plt.show()
""")

md(r"""
## 7. Verification: RK4 and `solve_ivp` against the Closed Form
Step 5 and Step 7 of the algorithm. If the numerical and analytical solutions agree to many digits, both the algebra and the code are right.
""")

code(r"""
# ---------------------------------------------------------------------------------
# 7.1 RK4 (h = 0.01 s) and SciPy solve_ivp vs exact for the three pitch cases
# ---------------------------------------------------------------------------------
print(f"{'regime':>18} {'max|RK4-exact| (deg)':>22} {'max|solve_ivp-exact| (deg)':>28}")
for cs in cases:
    tr, yr = rk4(damped_rhs, [theta0, 0.0], 4.0, 0.01, wn, cs["zeta"])
    xe, _ = exact(tr, wn, cs["zeta"], theta0, 0.0)
    err_rk4 = np.degrees(np.max(np.abs(yr[:, 0] - xe)))
    sol = solve_ivp(damped_rhs, (0, 4), [theta0, 0.0], args=(wn, cs["zeta"]),
                    t_eval=tr, rtol=1e-10, atol=1e-12)
    err_ivp = np.degrees(np.max(np.abs(sol.y[0] - xe)))
    print(f"{cs['regime']:>18} {err_rk4:22.3e} {err_ivp:28.3e}")
    assert err_rk4 < 2e-5 and err_ivp < 1e-6
print("\nAll numerical solutions agree with the closed form.")
""")

code(r"""
# ---------------------------------------------------------------------------------
# 7.2 Convergence of RK4: x'' + 0.4 x' + 4 x = 0, x0 = 1, v0 = 0 on [0, 5]
# ---------------------------------------------------------------------------------
errs = []
for h in (0.02, 0.01, 0.005):
    tr, yr = rk4(damped_rhs, [1.0, 0.0], 5.0, h, 2.0, 0.1)        # wn = 2, zeta = 0.1
    errs.append(np.max(np.abs(yr[:, 0] - exact(tr, 2.0, 0.1, 1.0, 0.0)[0])))
    print(f"h = {h:5.3f}   max error = {errs[-1]:.3e}   x(5) = {yr[-1,0]:.6f}")
print(f"error ratios: {errs[0]/errs[1]:.2f}, {errs[1]/errs[2]:.2f}   (fourth order -> about 16)")
""")

md(r"""
## 8. Energy Dissipation: $dE/dt = -c\dot\theta^2$
The energy $E=\tfrac12 J\dot\theta^2+\tfrac12 k\theta^2$ must never increase, and the energy lost must equal the work done by the damper, $\int c\dot\theta^2\,dt$.
""")

code(r"""
# ---------------------------------------------------------------------------------
# 8.1 Energy budget of the three pitch recoveries
# ---------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 4))
for cs in cases:
    E = 0.5 * J * cs["q"]**2 + 0.5 * k * cs["th"]**2               # total mechanical energy (J)
    D = np.concatenate([[0], np.cumsum(0.5 * (cs["c"] * cs["q"][1:]**2 + cs["c"] * cs["q"][:-1]**2) * np.diff(t))])
    ax.plot(t, 1000 * E, color=COL[cs["regime"]], label=f"E(t), {cs['regime']}")
    balance = np.max(np.abs(E + D - E[0])) / E[0]                  # E + dissipated = E0 ?
    print(f"{cs['regime']:>18}: E0 = {1000*E[0]:.3f} mJ, E(4 s) = {1000*E[-1]:.5f} mJ, "
          f"energy never increases: {np.all(np.diff(E) <= 1e-15)}, balance error = {balance:.1e}")
ax.set_xlabel("time (s)"); ax.set_ylabel("energy (mJ)"); ax.legend()
ax.set_title("Mechanical energy is removed by the damper")
plt.show()
""")

md(r"""
## 9. Poles in the $s$-Plane
The roots of $Js^2+cs+k=0$ for the three tunings, and the path of the poles as $\zeta$ increases from 0 to 3.
""")

code(r"""
# ---------------------------------------------------------------------------------
# 9.1 Pole locations
# ---------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 5))
zz = np.linspace(0, 3, 600)
path = np.array([np.roots([1, 2 * z * wn, wn**2]) for z in zz])
ax.plot(path[:, 0].real, path[:, 0].imag, ".", ms=1.5, color="grey")
ax.plot(path[:, 1].real, path[:, 1].imag, ".", ms=1.5, color="grey")
for cs in cases:
    r = np.roots([J, cs["c"], k])
    ax.plot(r.real, r.imag, "x", ms=12, mew=3, color=COL[cs["regime"]], label=f"{cs['regime']}: {np.round(r, 2)}")
ax.axvline(0, color="k", lw=0.8); ax.axhline(0, color="k", lw=0.8)
ax.axvspan(-25, 0, color="green", alpha=0.05)
ax.set_xlim(-24, 2); ax.set_xlabel("Re s (1/s)"); ax.set_ylabel("Im s (rad/s)")
ax.set_title("Poles of the pitch axis (stable: left half-plane)"); ax.legend(fontsize=8, loc="lower left")
plt.show()
""")

md(r"""
## 10. Application: Landing-Gear Shock Absorber
One leg of a 2.4 kg drone: $m = 0.6$ kg, $k = 6000$ N/m ($\omega_n = 100$ rad/s, $c_c = 120$ N s/m), touching down at $v_0 = 1.5$ m/s with $x_0 = 0$. We want a small **peak compression** and a small **peak force** $kx + c\dot x$ on the airframe. *(Illustrative values.)*
""")

code(r"""
# ---------------------------------------------------------------------------------
# 10.1 Peak compression and peak force against the damping ratio
# ---------------------------------------------------------------------------------
mg, kg, v0g = 0.6, 6000.0, -1.5
wng = np.sqrt(kg / mg)
tg = np.linspace(0, 0.3, 30001)

def gear_peaks(z):
    xg, vg = exact(tg, wng, z, 0.0, v0g)
    cg = 2 * z * np.sqrt(kg * mg)
    return -xg.min(), np.max(-(kg * xg + cg * vg))      # compression (m), force (N)

for z in (0.0, 0.3, 0.5, 1.0, 2.0):
    xm, Fm = gear_peaks(z)
    print(f"zeta = {z:4.2f}   c = {2*z*np.sqrt(kg*mg):6.1f} N s/m   max compression = {1000*xm:6.2f} mm   peak force = {Fm:6.1f} N")
best = minimize_scalar(lambda z: gear_peaks(z)[1], bounds=(0.05, 1.5), method="bounded")
print(f"\nminimum peak force {gear_peaks(best.x)[1]:.1f} N at zeta = {best.x:.3f}")

zz = np.linspace(0.02, 2, 200); res = np.array([gear_peaks(z) for z in zz])
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for z, col in [(0.0, "grey"), (best.x, "#0f7c8c"), (1.0, "#2e8b57"), (2.0, "#6c3483")]:
    ax[0].plot(1000 * tg[:15000], -1000 * exact(tg, wng, z, 0, v0g)[0][:15000], color=col, label=f"ζ = {z:.3g}")
ax[0].set_xlabel("time (ms)"); ax[0].set_ylabel("compression (mm)"); ax[0].legend(); ax[0].set_title("Leg compression")
ax[1].plot(zz, res[:, 1], color="#12355b", label="peak force (N)")
ax[1].plot(zz, 1000 * res[:, 0] * 10, "--", color="#e07a1f", label="peak compression (mm) × 10")
ax[1].axvline(best.x, color="#0f7c8c", ls=":"); ax[1].set_xlabel("ζ"); ax[1].legend(); ax[1].set_title("Design trade-off")
plt.show()
""")

md(r"""
## 11. Application: Camera-Gimbal Damping Tuning
Gimbal tilt axis: $J_g\ddot\theta + K_d\dot\theta + K_p\theta = 0$ with $J_g = 0.002$ kg m², $K_p = 0.5$ N m/rad. Which derivative gain $K_d$ settles the picture fastest? *(Illustrative values.)*
""")

code(r"""
# ---------------------------------------------------------------------------------
# 11.1 Gimbal response for several derivative gains
# ---------------------------------------------------------------------------------
Jg, Kp = 0.002, 0.5
wng2 = np.sqrt(Kp / Jg)
tg2 = np.linspace(0, 4.0, 40001)            # long enough for the lightly damped case to settle
plt.figure(figsize=(10, 4))
for z in (0.1, 0.4, 1 / np.sqrt(2), 1.0, 2.0):
    Kd = 2 * z * np.sqrt(Kp * Jg)                           # derivative gain for this zeta
    xg, _ = exact(tg2, wng2, z, 1.0, 0.0)
    ts = settling_time(tg2, xg, 1.0)
    plt.plot(tg2, xg, label=f"Kd = {1000*Kd:5.1f} mN m s/rad (ζ = {z:.3f}), t_s = {ts:.3f} s")
plt.axhspan(-0.02, 0.02, color="green", alpha=0.12); plt.axhline(0, color="grey", lw=0.8)
plt.xlim(0, 1.0); plt.xlabel("time (s)"); plt.ylabel("tilt error θ/θ0"); plt.legend(fontsize=8)
plt.title(f"Gimbal tuning (ω_n = {wng2:.2f} rad/s, critical Kd = {1000*2*np.sqrt(Kp*Jg):.1f} mN m s/rad)")
plt.show()
""")

md(r"""
## 12. Identifying $\zeta$ from a Decaying Record (synthetic data)
The cell below **generates a synthetic roll record** from the model ($f_n = 1.2$ Hz, $\zeta = 0.06$) and adds random noise. It is **not measured flight data**; it is used to practise the logarithmic-decrement method: find the peaks, fit $\ln x_n$ against $n$, slope $=-\delta$.
""")

code(r"""
# ---------------------------------------------------------------------------------
# 12.1 SYNTHETIC record + logarithmic decrement by straight-line fit
# ---------------------------------------------------------------------------------
rng = np.random.default_rng(4)                                 # fixed seed: reproducible "data"
wn_true, z_true = 2 * np.pi * 1.2, 0.06
ts_ = np.arange(0, 5, 0.005)
roll = exact(ts_, wn_true, z_true, 10.0, 0.0)[0] + rng.normal(0, 0.12, ts_.size)   # degrees
idx, _ = find_peaks(roll, distance=int(0.6 / (1.2 * 0.005)), height=0.8)
n = np.arange(len(idx)); slope, icpt = np.polyfit(n, np.log(roll[idx]), 1)
delta = -slope
zeta_est = delta / np.sqrt(4 * np.pi**2 + delta**2)
Td = np.mean(np.diff(ts_[idx])); wd_est = 2 * np.pi / Td; wn_est = wd_est / np.sqrt(1 - zeta_est**2)
print("peaks (deg):", np.round(roll[idx], 3))
print(f"delta = {delta:.4f}, zeta = {zeta_est:.4f} (true {z_true}),  wn = {wn_est:.3f} rad/s (true {wn_true:.3f})")
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(ts_, roll, lw=1, label="SYNTHETIC roll record"); ax[0].plot(ts_[idx], roll[idx], "ro", label="peaks")
ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("roll (deg)"); ax[0].legend()
ax[1].plot(n, np.log(roll[idx]), "ro"); ax[1].plot(n, icpt + slope * n, label=f"slope = -δ = {slope:.4f}")
ax[1].set_xlabel("peak number n"); ax[1].set_ylabel("ln x_n"); ax[1].legend()
plt.show()
""")

md(r"""
## 13. Explore: Your Own Drone
Change the inputs of the call at the bottom of the next cell (your group's inertia, stiffness, damping and gust) and re-run. The function classifies the system, prints the key numbers and draws all four plots.
""")

code(r"""
# ---------------------------------------------------------------------------------
# 13.1 Re-usable damped-oscillator study
# ---------------------------------------------------------------------------------
def damped_study(m, c, k, x0_deg=15.0, v0_deg=0.0, t_end=4.0, title="my drone"):
    wn, z, disc, reg = classify(m, c, k)
    tt = np.linspace(0, t_end, 4001)
    x, v = exact(tt, wn, z, np.radians(x0_deg), np.radians(v0_deg))
    print(f"{title}: omega_n = {wn:.3f} rad/s, zeta = {z:.3f}, Delta = {disc:.4g}, regime: {reg}")
    print(f"   critical damping c_c = {2*np.sqrt(k*m):.4f};  Q = {1/(2*z) if z > 0 else np.inf:.3f}")
    if z < 1:
        wd = wn * np.sqrt(1 - z**2)
        print(f"   omega_d = {wd:.3f} rad/s, overshoot = {100*np.exp(-np.pi*z/np.sqrt(1-z**2)):.1f} %, "
              f"log decrement = {2*np.pi*z/np.sqrt(1-z**2):.3f}")
    print(f"   2 % settling time = {settling_time(tt, x, np.radians(x0_deg)):.3f} s")
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(tt, np.degrees(x), color=COL.get(reg, "k")); ax[0].set_title("angle (deg)")
    if z < 1:
        A = np.degrees(np.hypot(np.radians(x0_deg), (np.radians(v0_deg) + z*wn*np.radians(x0_deg)) / (wn*np.sqrt(1-z**2))))
        ax[0].plot(tt, A * np.exp(-z * wn * tt), "--", color="grey"); ax[0].plot(tt, -A * np.exp(-z * wn * tt), "--", color="grey")
    ax[1].plot(tt, np.degrees(v), color=COL.get(reg, "k")); ax[1].set_title("rate (deg/s)")
    ax[2].plot(np.degrees(x), np.degrees(v), color=COL.get(reg, "k")); ax[2].set_title("phase portrait")
    for a in ax[:2]: a.set_xlabel("t (s)")
    ax[2].set_xlabel("angle (deg)"); plt.suptitle(title); plt.tight_layout(); plt.show()

# Example: mini-project drone (J = 0.045 kg m^2, k = 1.8 N m/rad) with c = 0.35 N m s/rad
damped_study(m=0.045, c=0.35, k=1.8, title="Mini-project: J = 0.045, k = 1.8, c = 0.35")
""")

md(r"""
## 14. Results and Conclusions

* The damped oscillator $m\ddot x+c\dot x+kx=0$ has roots $-\zeta\omega_n\pm\omega_n\sqrt{\zeta^2-1}$; the sign of $c^2-4mk$ (equivalently $\zeta<1$, $=1$, $>1$) decides the regime. SymPy's solutions satisfy the equation and initial conditions exactly.
* **UAV pitch after a 15° gust** ($\omega_n = 6$ rad/s):
  * **underdamped** $\zeta=0.2$ ($c=0.072$): swings to **−7.90° at 0.534 s**, then +4.16°; peak rate 68.1 °/s; settles (2 %) in **3.27 s**;
  * **critically damped** $\zeta=1$ ($c=0.36$): $\theta=15(1+6t)e^{-6t}$ deg, never crosses level, settles in **0.97 s**;
  * **overdamped** $\zeta=2$ ($c=0.72$): roots −1.61 and −22.39 s⁻¹, sluggish, settles in **2.48 s**.
* RK4 with $h=0.01$ s agrees with the closed form to about $10^{-5}$ degree or better (largest error, $1.1\times10^{-5}$°, for the overdamped case with its fast root −22.4 s⁻¹); halving $h$ divides the error by about 16 (fourth order).
* The energy never increases and the energy lost equals $\int c\dot\theta^2\,dt$.
* **Landing gear:** critical damping halves the stroke but doubles the peak force (180 N vs 90 N undamped); the force is smallest near $\zeta\approx0.27$ (≈73 N).
* **Gimbal:** $K_d\approx0.7$–$1\times$ the critical gain (45–63 mN m s/rad) settles the picture in about 0.37 s.
* **Identification:** the logarithmic decrement of the synthetic roll record gives $\zeta\approx0.057$ (true 0.06).

### Exercises
1. Find the damping coefficient $c$ that minimises the 2 % settling time of the pitch axis. (Hint: $\zeta\approx0.78$.)
2. Using the same gains, what is $\zeta$ for the roll axis with $I_{xx}=0.020$ kg m²? Which regime is it?
3. Give the drone an initial pitch rate of −100 °/s as well as the 15° angle. Does the critically damped response now cross level?
4. Replace the linear damper by $c_2\dot\theta|\dot\theta|$ and solve with `solve_ivp`. Is the logarithmic decrement still constant?
""")

nb["cells"] = cells
nb["metadata"] = {
    "colab": {"provenance": [], "toc_visible": True,
              "name": "Practical4_Damped_Oscillations_UAV.ipynb"},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, out)
print("notebook written:", out, "with", len(cells), "cells")
