"""Build the Colab notebook for Practical 6 (1D heat equation, finite differences) with nbformat."""
import sys
import nbformat as nbf

out = sys.argv[1] if len(sys.argv) > 1 else "Practical6_Heat_Equation_UAV_Thermal.ipynb"
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================================
md(r"""
# Practical 6: Numerical Solution of the Heat Equation (1D)
### Basic Finite Difference Approach & Visualization of Temperature Distribution

| | |
|---|---|
| **Course** | B.Sc. Drone Science, Semester IV (Minor-6: Practical) |
| **Subject** | BDSFP4P02: Differential Equations |
| **Course Instructor** | Amogh Lanjewar |
| **Tools** | Python 3 · NumPy · Matplotlib (pre-installed on Google Colab) |

---

## Aim
1. To derive and understand the **1D heat (diffusion) equation** $\partial u/\partial t = \alpha\,\partial^2 u/\partial x^2$.
2. To implement the explicit **Forward-Time Central-Space (FTCS)** finite-difference scheme **from scratch with NumPy**.
3. To test the **stability condition** $r = \alpha\Delta t/\Delta x^2 \le 1/2$ and see what happens when it is violated.
4. To simulate heat conduction along an **aluminium UAV motor arm attached to an 85 °C motor**, and to visualise the result as temperature profiles, a **2D space–time heat map** and a **3D surface**.
5. To compare FTCS with the implicit **BTCS** and **Crank–Nicolson** schemes, and to study a **battery heatsink strip**.

> **How to use this notebook:** run the cells from top to bottom with **Shift + Enter** (or *Runtime → Run all*). Read each text cell before the code cell below it. Every line of code is commented. Nothing needs to be installed.
>
> **About the numbers:** material properties are typical handbook values (aluminium 6061-T6: $k = 167$ W/(m K), $\rho = 2700$ kg/m³, $c = 896$ J/(kg K)); the drone geometry (200 mm arm, 85 °C motor, 120×20×2 mm heatsink strip, $h$ = 25–40 W/(m² K)) is an **illustrative example**, not a measurement of a particular product.
""")

md(r"""
## 1. Theory Summary

### 1.1 Derivation of the heat equation (energy balance)
Take a thin slice $[x, x+\Delta x]$ of a rod with cross-section $A$, density $\rho$ and specific heat $c$.

* **Fourier's law:** the conductive heat flux is $q = -k\,\dfrac{\partial u}{\partial x}$ (heat flows from hot to cold).
* **Energy balance:** rate of change of stored energy = heat in − heat out:
$$\frac{\partial}{\partial t}\big(\rho c A\,\Delta x\,u\big) = q(x)A - q(x+\Delta x)A .$$
* Divide by $\rho c A\Delta x$, let $\Delta x\to0$ and insert Fourier's law:

$$\boxed{\;\frac{\partial u}{\partial t} = \alpha\,\frac{\partial^2 u}{\partial x^2},\qquad \alpha = \frac{k}{\rho c}\ \ [\mathrm{m^2/s}]\;}$$

$\alpha$ is the **thermal diffusivity**. In words: *the temperature rises where the profile is curved upward and falls where it is curved downward.*

With convective loss from the surface (perimeter $P$, coefficient $h$) the equation gains a term: $u_t = \alpha u_{xx} - \beta(u - u_\infty)$, $\beta = hP/(\rho c A)$.

### 1.2 Initial and boundary conditions
| Type | Formula | Drone example |
|---|---|---|
| Initial condition | $u(x,0) = f(x)$ | arm starts at ambient 25 °C |
| **Dirichlet** (fixed temperature) | $u(0,t) = T_m$ | motor end held at 85 °C |
| **Neumann** (fixed flux; insulated if 0) | $\partial u/\partial x\,(L,t) = 0$ | foam-capped end, free tip of a heatsink |
| Robin (convective) | $-k u_x = h_c(u - u_\infty)$ | end exposed to air flow |

### 1.3 Finite-difference approximations (from Taylor series)
$$\frac{\partial u}{\partial t}\Big|_i^n \approx \frac{u_i^{n+1} - u_i^n}{\Delta t}\ \ (O(\Delta t)),\qquad
\frac{\partial^2 u}{\partial x^2}\Big|_i^n \approx \frac{u_{i+1}^n - 2u_i^n + u_{i-1}^n}{\Delta x^2}\ \ (O(\Delta x^2)).$$

### 1.4 The FTCS scheme
Grid: $x_i = i\,\Delta x$ ($i = 0..N$), $t_n = n\,\Delta t$; $u_i^n \approx u(x_i, t_n)$.

$$\boxed{\;u_i^{n+1} = u_i^n + r\,\big(u_{i+1}^n - 2u_i^n + u_{i-1}^n\big),\qquad r = \frac{\alpha\,\Delta t}{\Delta x^2}\;}$$

4-point stencil: three known values at level $n$ give one new value at level $n+1$:
```
   level n+1 :              u[i]^(n+1)
                                |
   level n   :   u[i-1]^n --- u[i]^n --- u[i+1]^n
```
**Insulated end (ghost node $u_{N+1} = u_{N-1}$):** $u_N^{n+1} = u_N^n + 2r\,(u_{N-1}^n - u_N^n)$.

### 1.5 Stability (von Neumann / "CFL" condition for diffusion)
A single Fourier error mode $e_i^n = G^n e^{\mathrm{i}\theta i}$ is multiplied each step by
$$G(\theta) = 1 - 4r\sin^2(\theta/2).$$
$|G| \le 1$ for all $\theta$ **if and only if**
$$\boxed{\;r = \frac{\alpha\,\Delta t}{\Delta x^2} \le \frac12 \quad\Longleftrightarrow\quad \Delta t \le \frac{\Delta x^2}{2\alpha}\;}$$
If $r > 1/2$ the grid-scale saw-tooth mode ($\theta = \pi$) grows like $(1 - 4r)^n$, alternating in sign: the solution **explodes**.

### 1.6 Implicit schemes (unconditionally stable)
* **BTCS:** $-r u_{i-1}^{n+1} + (1+2r)u_i^{n+1} - r u_{i+1}^{n+1} = u_i^n$ — first order in time, $G = 1/(1 + 4r s)$.
* **Crank–Nicolson:** $-\tfrac r2 u_{i-1}^{n+1} + (1+r)u_i^{n+1} - \tfrac r2 u_{i+1}^{n+1} = \tfrac r2 u_{i-1}^n + (1-r)u_i^n + \tfrac r2 u_{i+1}^n$ — second order, $G = (1-2rs)/(1+2rs)$.

Both need a **tridiagonal solve** each step (Thomas algorithm, $O(N)$ work); $s = \sin^2(\theta/2)$.
""")

md(r"""
## 2. Algorithm (step by step)
1. **Input** $L$, $\alpha$ (or $k,\rho,c$), final time $t_f$, number of intervals $N$, mesh ratio $r$, initial profile and boundary data.
2. **Grid:** $\Delta x = L/N$, $x_i = i\Delta x$.
3. **Time step:** $\Delta t = r\,\Delta x^2/\alpha$, number of steps $n_{\max} = \lceil t_f/\Delta t\rceil$.
4. **Stability check:** if $r > 1/2$ → stop; reduce $\Delta t$ or use BTCS / Crank–Nicolson.
5. **Initialise** $u_i^0 = f(x_i)$ and set the boundary values.
6. **Time loop** for $n = 0, \dots, n_{\max}-1$:
   * (a) interior: $u_i^{n+1} = u_i^n + r(u_{i+1}^n - 2u_i^n + u_{i-1}^n)$;
   * (b) boundaries: Dirichlet → set value; Neumann → ghost-node formula;
   * (c) store snapshots.
7. **Verify** against the exact Fourier-series solution and by grid refinement.
8. **Visualise:** profiles $T(x)$, space–time heat map, 3D surface; interpret for the drone.

## 3. Flowchart
```
        ┌─────────────────────────────────────────────────────┐
        │ START: L, α, t_f, N, r, initial profile f(x), BCs   │
        └──────────────────────────┬──────────────────────────┘
                                   ▼
        ┌─────────────────────────────────────────────────────┐
        │ Grid: Δx = L/N, x_i = iΔx ;  Δt = rΔx²/α ; n_max     │◄────────────┐
        └──────────────────────────┬──────────────────────────┘             │ new Δt
                                   ▼                                        │
                        ◇  Stability: r ≤ 1/2 ?  ◇ ── no ──► UNSTABLE: reduce Δt
                                   │ yes                      or use BTCS / Crank–Nicolson
                                   ▼
        ┌─────────────────────────────────────────────────────┐
        │ Initialise u_i⁰ = f(x_i); set boundary values; n = 0 │
        └──────────────────────────┬──────────────────────────┘
                                   ▼
        ┌─────────────────────────────────────────────────────┐◄────────────┐
        │ Interior: u_i^(n+1) = u_i^n + r(u_(i+1) − 2u_i + u_(i−1))│             │
        └──────────────────────────┬──────────────────────────┘             │
                                   ▼                                        │
        ┌─────────────────────────────────────────────────────┐             │
        │ Boundaries: Dirichlet u_0 = 85 °C ;                  │             │
        │ Neumann u_N^(n+1) = u_N + 2r(u_(N−1) − u_N)          │             │ no:
        └──────────────────────────┬──────────────────────────┘             │ next
                                   ▼                                        │ step
        ┌─────────────────────────────────────────────────────┐             │
        │ Store snapshot ; n ← n + 1                          │             │
        └──────────────────────────┬──────────────────────────┘             │
                                   ▼                                        │
                            ◇  n = n_max ?  ◇ ──────────────────────────────┘
                                   │ yes
                                   ▼
        ┌─────────────────────────────────────────────────────┐
        │ VERIFY: exact series, steady state, grid refinement │
        └──────────────────────────┬──────────────────────────┘
                                   ▼
        ┌─────────────────────────────────────────────────────┐
        │ PLOT: T(x) snapshots, heat map, 3D surface ; END    │
        └─────────────────────────────────────────────────────┘
```
The same flowchart is drawn as a figure by the next code cell.
""")

code(r"""
# ---------------------------------------------------------------- set-up
import numpy as np                      # arrays and vectorised arithmetic
import matplotlib.pyplot as plt         # plotting
from matplotlib.patches import FancyBboxPatch, Polygon

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
np.set_printoptions(precision=4, suppress=True)
print("NumPy", np.__version__, "- ready")
""")

code(r"""
# ---------------------------------------------------------------- flowchart drawn with Matplotlib
def draw_flowchart():
    fig, ax = plt.subplots(figsize=(8.5, 10.5)); ax.set_xlim(0, 10); ax.set_ylim(0, 13); ax.axis("off")
    def box(x, y, text, fc="#eef4fa", ec="#12355b", w=6.4, h=0.8, shape="rect"):
        if shape == "diamond":                                    # decision box
            ax.add_patch(Polygon([[x - w/2, y], [x, y + h/2], [x + w/2, y], [x, y - h/2]], fc="#fdf2e9", ec="#e07a1f", lw=1.8))
        else:                                                     # process / terminal box
            ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.05,rounding_size=0.2" if shape == "term" else "square,pad=0.05",
                                        fc=fc, ec=ec, lw=1.8))
        ax.text(x, y, text, ha="center", va="center", fontsize=9.5)
    def arr(p, q, txt=None):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color="#5d6d7e", lw=1.5))
        if txt: ax.text((p[0] + q[0]) / 2 + 0.15, (p[1] + q[1]) / 2 + 0.1, txt, fontsize=8.5, color="#5d6d7e")
    box(5, 12.3, "START: L, α, t_f, N, r, initial profile, BCs", fc="#e7f5f6", ec="#0f7c8c", shape="term")
    box(5, 11.1, "Grid: Δx = L/N ;  Δt = r Δx²/α ;  n_max = ceil(t_f/Δt)")
    box(5, 9.8, "r ≤ 1/2 ?", w=3.2, h=1.1, shape="diamond")
    box(8.6, 9.8, "UNSTABLE:\nreduce Δt or\nuse BTCS / CN", fc="#eaf7ee", ec="#2e8b57", w=2.4, h=1.2)
    box(5, 8.5, "Initialise u_i⁰ = f(x_i); set boundaries; n = 0")
    box(5, 7.3, "Interior: u_i ← u_i + r (u_{i+1} − 2u_i + u_{i−1})")
    box(5, 6.1, "Boundaries: Dirichlet set value; Neumann ghost node")
    box(5, 4.9, "Store snapshot;  n ← n + 1")
    box(5, 3.7, "n = n_max ?", w=3.2, h=1.1, shape="diamond")
    box(5, 2.4, "Verify: exact series / steady state / refinement")
    box(5, 1.2, "Plot profiles, heat map, 3D surface — END", fc="#e7f5f6", ec="#0f7c8c", shape="term")
    for y0, y1 in [(11.9, 11.5), (10.7, 10.35), (9.25, 8.9), (8.1, 7.7), (6.9, 6.5), (5.7, 5.3), (4.5, 4.25), (3.15, 2.8), (2.0, 1.6)]:
        arr((5, y0), (5, y1), "yes" if y0 in (9.25, 3.15) else None)
    arr((6.6, 9.8), (7.35, 9.8)); ax.text(6.8, 9.95, "no", fontsize=8.5, color="#5d6d7e")
    ax.annotate("", xy=(8.2, 11.1), xytext=(8.6, 10.4), arrowprops=dict(arrowstyle="-|>", color="#5d6d7e", lw=1.5, connectionstyle="angle,angleA=90,angleB=0"))
    ax.plot([3.4, 1.2, 1.2], [3.7, 3.7, 7.3], color="#5d6d7e", lw=1.5)
    arr((1.2, 7.3), (1.8, 7.3)); ax.text(0.3, 5.5, "no:\nnext\nstep", fontsize=8.5, color="#5d6d7e")
    ax.set_title("Flowchart of the FTCS time-stepping algorithm", fontsize=12, color="#12355b")
    plt.show()

draw_flowchart()
""")

md(r"""
## 4. Material Properties and Thermal Diffusivity
$\alpha = k/(\rho c)$ decides **how fast** temperature changes spread. The time for heat to cross a distance $\ell$ scales like $\ell^2/\alpha$.
""")
code(r"""
# ---------------------------------------------------------------- materials (typical handbook values, illustrative)
MATERIALS = {                       #   k [W/(m K)], rho [kg/m^3], c [J/(kg K)]
    "Aluminium 6061-T6":             (167.0, 2700.0, 896.0),
    "Carbon-fibre laminate (axial)": (7.0,   1600.0, 800.0),
    "Copper":                        (401.0, 8933.0, 385.0),
    "Stainless steel 304":           (14.9,  7900.0, 477.0),
}
L = 0.20                                            # arm length [m]
print(f"{'material':32s} {'alpha [m^2/s]':>14s} {'tau1 = L^2/(pi^2 alpha) [s]':>30s}")
for name, (k, rho, c) in MATERIALS.items():
    a = k / (rho * c)                               # thermal diffusivity
    print(f"{name:32s} {a:14.3e} {L**2/(np.pi**2*a):30.1f}")

k_al, rho_al, c_al = MATERIALS["Aluminium 6061-T6"]
alpha = k_al / (rho_al * c_al)                      # used for the motor arm below
print(f"\nAluminium arm: alpha = {alpha:.4e} m^2/s")
""")

md(r"""
## 5. The FTCS Solver (from scratch with NumPy)
The function below implements Steps 5–6 of the algorithm. Boundary conditions are given as tuples:
* `("D", value)` → **Dirichlet**, the end is held at `value`;
* `("N", g*dx)` → **Neumann** $u_x = g$ via a ghost node (use `("N", 0.0)` for an **insulated** end).

An optional loss term `beta_dt` adds $-\beta\Delta t\,(u - u_\infty)$ for convection from the surface.
""")
code(r"""
def ftcs(u0, r, nsteps, left=("D", None), right=("D", None), beta_dt=0.0, u_inf=0.0, store_every=1):
    # Explicit FTCS solver for u_t = alpha u_xx (- beta (u - u_inf)).
    # u0: initial temperatures at the N+1 nodes; r = alpha dt / dx^2; nsteps: number of time steps.
    # Returns an array with one row per stored time level.
    u = np.array(u0, dtype=float)                   # current level (copy, so u0 is not modified)
    out = [u.copy()]                                # stored levels, starting with t = 0
    for n in range(1, nsteps + 1):
        un = u.copy()                               # level n, kept unchanged while level n+1 is built
        # interior nodes i = 1..N-1 (vectorised: un[2:] is u_{i+1}, un[:-2] is u_{i-1})
        u[1:-1] = un[1:-1] + r * (un[2:] - 2.0 * un[1:-1] + un[:-2]) - beta_dt * (un[1:-1] - u_inf)
        # ---- left boundary (x = 0)
        if left[0] == "D":
            u[0] = un[0] if left[1] is None else left[1]          # Dirichlet: just set the value
        else:                                                     # Neumann: ghost u_{-1} = u_1 - 2 g dx
            ghost = un[1] - 2.0 * left[1]
            u[0] = un[0] + r * (un[1] - 2.0 * un[0] + ghost) - beta_dt * (un[0] - u_inf)
        # ---- right boundary (x = L)
        if right[0] == "D":
            u[-1] = un[-1] if right[1] is None else right[1]
        else:                                                     # Neumann: ghost u_{N+1} = u_{N-1} + 2 g dx
            ghost = un[-2] + 2.0 * right[1]
            u[-1] = un[-1] + r * (ghost - 2.0 * un[-1] + un[-2]) - beta_dt * (un[-1] - u_inf)
        if n % store_every == 0:                    # keep only every 'store_every'-th level
            out.append(u.copy())
    return np.array(out)


def arm_exact(x, t, L=0.20, Tm=85.0, Th=25.0, alpha=alpha, nterms=400):
    # Exact Fourier-series solution: u(0,t)=Tm, u(L,t)=Th, u(x,0)=Th.
    x = np.asarray(x, dtype=float)
    u = Tm - (Tm - Th) * x / L                      # steady straight line
    for n in range(1, nterms + 1):                  # decaying sine modes
        u = u - 2*(Tm - Th)/(n*np.pi) * np.exp(-alpha*(n*np.pi/L)**2 * t) * np.sin(n*np.pi*x/L)
    return u

print("solvers defined")
""")

md(r"""
## 6. Hand Calculation Check: 5 Nodes, 3 Time Steps (Worked Example W1)
Arm of $L = 0.2$ m with $N = 4$ intervals ($\Delta x = 0.05$ m), motor end 85 °C, hub 25 °C, start 25 °C, $r = 0.25$:

$u_i^{n+1} = 0.25\,u_{i-1}^n + 0.5\,u_i^n + 0.25\,u_{i+1}^n$.

| $n$ | $u_1$ | $u_2$ | $u_3$ |
|---|---|---|---|
| 1 | 40 | 25 | 25 |
| 2 | 47.5 | 28.75 | 25 |
| 3 | 52.1875 | 32.5 | 25.9375 |
""")
code(r"""
u_hand = ftcs([85, 25, 25, 25, 25], r=0.25, nsteps=3, left=("D", 85.0), right=("D", 25.0))
dt_hand = 0.25 * 0.05**2 / alpha                                  # dt = r dx^2 / alpha
for n, row in enumerate(u_hand):
    print(f"n = {n}  (t = {n*dt_hand:6.2f} s):", row)
assert np.allclose(u_hand[3], [85, 52.1875, 32.5, 25.9375, 25]), "does not match the hand calculation"
print("matches the hand calculation exactly.  Exact solution at t = 3 dt:",
      np.round(arm_exact(np.array([0.05, 0.10, 0.15]), 3*dt_hand), 3))
""")

md(r"""
## 7. Drone Example: Heat Conduction Along an Aluminium UAV Motor Arm
A 200 mm aluminium arm connects a **brushless motor at 85 °C** ($x = 0$) to the central hub ($x = L$), held at ambient **25 °C**. The arm starts at 25 °C. We use $N = 40$ intervals ($\Delta x = 5$ mm) and $r = 0.4$.
""")
code(r"""
# ---------------------------------------------------------------- problem data
L, N = 0.20, 40                          # arm length [m], number of intervals
T_motor, T_hub, T0 = 85.0, 25.0, 25.0    # motor end, hub end and initial temperature [C]
t_final = 600.0                          # simulate 10 minutes [s]
r = 0.4                                  # mesh ratio (must be <= 0.5)

dx = L / N                               # grid spacing [m]
x = np.linspace(0.0, L, N + 1)           # node positions x_0..x_N
dt = r * dx**2 / alpha                   # time step from the chosen r [s]
nsteps = int(round(t_final / dt))        # number of time steps
print(f"dx = {dx*1000:.1f} mm,  dt = {dt:.4f} s,  r = {r},  steps = {nsteps}")

# ---------------------------------------------------------------- stability check (Step 4)
if r > 0.5:
    raise ValueError(f"FTCS unstable: r = {r} > 0.5. Reduce dt or use an implicit scheme.")
print("stability check passed: r <= 0.5")

# ---------------------------------------------------------------- run
u0 = np.full(N + 1, T0); u0[0] = T_motor          # initial condition with the hot motor end
every = int(round(1.0 / dt))                      # store roughly once per second
U = ftcs(u0, r, nsteps, left=("D", T_motor), right=("D", T_hub), store_every=every)
t = np.arange(U.shape[0]) * every * dt            # times of the stored levels
print("stored array:", U.shape, " (time levels x nodes)")
print("temperature range:", U.min(), "to", U.max(), "C  (maximum principle: must stay in [25, 85])")
""")

md(r"""
### 7.1 Temperature distribution curves at different times
""")
code(r"""
plt.figure(figsize=(8, 4.6))
colors = plt.cm.inferno(np.linspace(0.15, 0.85, 7))
for col, s in zip(colors, [0, 10, 30, 60, 120, 300, 600]):
    j = np.argmin(np.abs(t - s))                                   # nearest stored time
    plt.plot(1000*x, U[j], "o", ms=3.5, color=col, mfc="white")    # FTCS nodes
    if s > 0:
        plt.plot(1000*x, arm_exact(x, t[j]), color=col, lw=1.8, label=f"t = {s} s")   # exact curve
plt.xlabel("distance from motor x [mm]"); plt.ylabel("T(x, t) [°C]")
plt.title("Aluminium motor arm: FTCS (circles) vs exact solution (lines)")
plt.legend(ncol=2); plt.ylim(20, 90); plt.show()

for s in (10, 30, 60, 120, 300, 600):
    j = np.argmin(np.abs(t - s))
    print(f"t = {t[j]:6.1f} s:  T(50 mm) = {U[j][10]:6.2f}  T(100 mm) = {U[j][20]:6.2f}  T(150 mm) = {U[j][30]:6.2f} C"
          f"   | max error vs exact = {np.max(np.abs(U[j] - arm_exact(x, t[j]))):.4f} K")
""")

md(r"""
### 7.2 2D space–time heat map
Each horizontal line is a temperature profile; each vertical line is the history at one point. White curves are isotherms.
""")
code(r"""
plt.figure(figsize=(8, 4.6))
sel = t <= 400
cs = plt.contourf(1000*x, t[sel], U[sel], levels=np.linspace(25, 85, 25), cmap="inferno")
cl = plt.contour(1000*x, t[sel], U[sel], levels=[30, 40, 50, 60, 70, 80], colors="white", linewidths=0.8)
plt.clabel(cl, fmt="%d °C", fontsize=8)
plt.colorbar(cs, label="T [°C]", ticks=np.arange(25, 86, 10))
plt.xlabel("x [mm]"); plt.ylabel("time t [s]"); plt.title("Space–time heat map of the motor arm"); plt.show()
""")

md(r"""
### 7.3 3D surface $T(x,t)$ and temperature histories
""")
code(r"""
fig = plt.figure(figsize=(12, 4.6))
ax = fig.add_subplot(1, 2, 1, projection="3d")
sel = t <= 300
X, TT = np.meshgrid(1000*x, t[sel])
ax.plot_surface(X, TT, U[sel], cmap="inferno", rstride=4, cstride=1, linewidth=0)
ax.set_xlabel("x [mm]"); ax.set_ylabel("t [s]"); ax.set_zlabel("T [°C]"); ax.view_init(27, -58)
ax.set_title("3D surface T(x, t)")
ax2 = fig.add_subplot(1, 2, 2)
for xm, col in zip((0.025, 0.05, 0.10, 0.15), ("#c0392b", "#e07a1f", "#6c3483", "#12355b")):
    i = int(round(xm / dx))
    ax2.plot(t, U[:, i], color=col, label=f"x = {xm*1000:.0f} mm")
    ax2.axhline(85 - 300*xm, color=col, ls=":", lw=1)              # steady value 85 - 300 x
ax2.set_xlim(0, 400); ax2.set_xlabel("t [s]"); ax2.set_ylabel("T [°C]"); ax2.legend()
ax2.set_title("Temperature histories (dotted: steady values)")
plt.tight_layout(); plt.show()
""")

md(r"""
## 8. Stability vs Instability: $r \le 0.5$ vs $r > 0.5$
We run the same arm on a coarse grid ($N = 20$, $\Delta x = 10$ mm) for about 20 s with $r = 0.45$ (stable), $r = 0.5$ (limit) and $r = 0.6$ (unstable).
For $r > 0.5$ the coefficient $1 - 2r$ of $u_i^n$ is **negative**, so each node overshoots its neighbours and a growing saw-tooth appears.
""")
code(r"""
Nc = 20; xc = np.linspace(0, L, Nc + 1); dxc = xc[1] - xc[0]
u0c = np.full(Nc + 1, 25.0); u0c[0] = 85.0
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
for ax, rr in zip(axs, (0.45, 0.50, 0.60)):
    dtc = rr * dxc**2 / alpha                        # time step for this r
    n = int(round(20.0 / dtc))                       # steps to reach about 20 s
    Uc = ftcs(u0c, rr, n, left=("D", 85.0), right=("D", 25.0))
    for col, kk in zip(plt.cm.inferno(np.linspace(0.15, 0.8, 4)), np.linspace(n//4, n, 4).astype(int)):
        ax.plot(1000*xc, Uc[kk], "o-", ms=3, color=col, label=f"step {kk} (t = {kk*dtc:.1f} s)")
    ax.plot(1000*xc, arm_exact(xc, n*dtc), "k--", lw=1, label="exact")
    G = 1 - 4*rr                                      # amplification of the worst (saw-tooth) mode
    ax.set_title(f"r = {rr}:  G(π) = {G:.2f}  -> " + ("stable" if abs(G) <= 1 else "UNSTABLE"),
                 color="green" if abs(G) <= 1 else "red")
    if rr > 0.5: ax.set_ylim(-150, 250)
    ax.set_xlabel("x [mm]"); ax.set_ylabel("u [°C]"); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()
""")
code(r"""
# growth of the deviation from steady state, log scale
plt.figure(figsize=(7.5, 4))
for rr in (0.40, 0.50, 0.51, 0.55, 0.60, 1.0):
    Uc = ftcs(u0c, rr, 200, left=("D", 85.0), right=("D", 25.0))
    dev = np.max(np.abs(Uc - (85 - 300*xc)), axis=1)  # distance from the steady straight line
    plt.semilogy(dev, label=f"r = {rr}")
    first = np.argmax(np.abs(Uc).max(axis=1) > 100) if np.abs(Uc).max() > 100 else None
    print(f"r = {rr:4.2f}:  |1-4r| = {abs(1-4*rr):.2f}   max|u| exceeds 100 C at step: {first}")
plt.ylim(1e-3, 1e12); plt.xlabel("time step n"); plt.ylabel("max |u - u_steady|")
plt.title("Errors decay for r <= 0.5 and grow geometrically for r > 0.5"); plt.legend(ncol=2); plt.show()
""")

md(r"""
### 8.1 Von Neumann amplification factor
$G(\theta) = 1 - 4r\sin^2(\theta/2)$ for FTCS. Stability needs $-1 \le G \le 1$ for every wave angle $\theta = k\Delta x \in [0, \pi]$.
""")
code(r"""
th = np.linspace(0, np.pi, 300)
plt.figure(figsize=(7.5, 4))
for rr in (0.25, 0.5, 0.6, 1.0):
    plt.plot(th, 1 - 4*rr*np.sin(th/2)**2, label=f"FTCS r = {rr}")
plt.plot(th, 1/(1 + 4*2*np.sin(th/2)**2), "k-.", label="BTCS r = 2")
plt.plot(th, (1 - 2*2*np.sin(th/2)**2)/(1 + 2*2*np.sin(th/2)**2), "k:", label="Crank–Nicolson r = 2")
plt.axhline(-1, color="red", ls="--"); plt.ylim(-3.2, 1.2)
plt.xlabel("θ = k Δx"); plt.ylabel("G(θ)"); plt.legend(); plt.title("Amplification factors"); plt.show()
""")

md(r"""
## 9. Verification: Grid Convergence
At fixed $r$ the FTCS error is $O(\Delta t) + O(\Delta x^2) = O(\Delta x^2)$, so halving $\Delta x$ should divide the error by about 4.
""")
code(r"""
t_check = 30.0
print(f"{'N':>4} {'dx [mm]':>8} {'steps':>7} {'max error [K]':>14} {'ratio':>7}")
prev = None
for Nn in (10, 20, 40, 80, 160):
    xx = np.linspace(0, L, Nn + 1); ddx = xx[1] - xx[0]
    n = int(round(t_check / (0.4 * ddx**2 / alpha)))          # steps for r close to 0.4
    rr = alpha * (t_check / n) / ddx**2                       # exact r so that n*dt = 30 s
    uu = np.full(Nn + 1, 25.0); uu[0] = 85.0
    err = np.max(np.abs(ftcs(uu, rr, n, ("D", 85.0), ("D", 25.0))[-1] - arm_exact(xx, t_check)))
    print(f"{Nn:4d} {ddx*1000:8.2f} {n:7d} {err:14.6f} {'' if prev is None else f'{prev/err:7.2f}'}")
    prev = err
""")

md(r"""
## 10. Implicit Schemes: BTCS and Crank–Nicolson (Thomas algorithm)
The $\theta$-method covers all three schemes: $\theta = 0$ FTCS, $\theta = 1/2$ Crank–Nicolson, $\theta = 1$ BTCS. Each implicit step solves a tridiagonal system with the **Thomas algorithm**.
""")
code(r"""
def thomas(a, b, c, d):
    # Solve a tridiagonal system: a = sub-diagonal (a[0] unused), b = diagonal, c = super-diagonal (c[-1] unused).
    n = len(b); cp = np.zeros(n); dp = np.zeros(n)
    cp[0], dp[0] = c[0] / b[0], d[0] / b[0]
    for i in range(1, n):                               # forward elimination
        m = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / m if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / m
    xs = np.zeros(n); xs[-1] = dp[-1]
    for i in range(n - 2, -1, -1):                      # back substitution
        xs[i] = dp[i] - cp[i] * xs[i + 1]
    return xs

def theta_scheme(u0, r, nsteps, theta, uL, uR):
    # theta-method with Dirichlet ends uL, uR (theta = 0 FTCS, 0.5 Crank-Nicolson, 1 BTCS).
    u = np.array(u0, dtype=float); u[0], u[-1] = uL, uR
    M = len(u) - 2                                      # number of interior unknowns
    a = np.full(M, -theta*r); b = np.full(M, 1 + 2*theta*r); c = np.full(M, -theta*r)
    out = [u.copy()]
    for n in range(nsteps):
        rhs = u[1:-1] + (1 - theta) * r * (u[2:] - 2*u[1:-1] + u[:-2])   # explicit part
        rhs[0] += theta * r * uL; rhs[-1] += theta * r * uR                # known boundary values
        u[1:-1] = thomas(a, b, c, rhs)
        out.append(u.copy())
    return np.array(out)

# hand-calculation checks (Worked Examples W6 and W7): one step with r = 1 on the 5-node grid
print("BTCS one step, r = 1:", theta_scheme([85, 25, 25, 25, 25], 1.0, 1, 1.0, 85, 25)[-1])
print("CN   one step, r = 1:", theta_scheme([85, 25, 25, 25, 25], 1.0, 1, 0.5, 85, 25)[-1])

# large time step r = 5 (10x the FTCS limit) on the fine arm grid, t = 60 s
rbig = 5.0; dtb = rbig * dx**2 / alpha; nb_ = int(round(60 / dtb))
plt.figure(figsize=(8, 4.4))
for th_, lab, mk in ((1.0, "BTCS", "s"), (0.5, "Crank–Nicolson", "o")):
    Ub = theta_scheme(np.full(N + 1, 25.0), rbig, nb_, th_, 85.0, 25.0)
    print(f"{lab:15s} r = {rbig}, {nb_} steps of {dtb:.2f} s: max error = {np.max(np.abs(Ub[-1] - arm_exact(x, nb_*dtb))):.4f} K")
    plt.plot(1000*x, Ub[-1], mk, mfc="white", label=lab)
plt.plot(1000*x, arm_exact(x, nb_*dtb), "k-", label="exact")
plt.title(f"Implicit schemes with r = {rbig}: stable and accurate (FTCS would explode)")
plt.xlabel("x [mm]"); plt.ylabel("u [°C]"); plt.legend(); plt.show()
""")

md(r"""
## 11. Effect of Boundary Condition and Material
* **Insulated hub** (Neumann, $u_x(L) = 0$): heat cannot leave, the arm slowly heats up to the motor temperature.
* **Carbon-fibre arm:** $\alpha$ is 12.6 times smaller, so every time scale is 12.6 times longer.
""")
code(r"""
fig, axs = plt.subplots(1, 2, figsize=(13, 4.3))
UN = ftcs(u0, r, nsteps, left=("D", T_motor), right=("N", 0.0), store_every=every)   # insulated hub end
for col, s in zip(plt.cm.inferno(np.linspace(0.2, 0.8, 4)), (15, 60, 180, 600)):
    j = np.argmin(np.abs(t - s))
    axs[0].plot(1000*x, U[j], "--", color=col, lw=1.2)
    axs[0].plot(1000*x, UN[j], color=col, lw=2, label=f"t = {s} s")
axs[0].set_title("Insulated hub (solid) vs hub at 25 °C (dashed)"); axs[0].set_xlabel("x [mm]"); axs[0].set_ylabel("T [°C]"); axs[0].legend()

tt = np.linspace(0, 1800, 400)
for name, col in zip(MATERIALS, ("#4a90d9", "#5d6d7e", "#e07a1f", "#6c3483")):
    k_, rho_, c_ = MATERIALS[name]
    axs[1].plot(tt/60, arm_exact(0.1, tt, alpha=k_/(rho_*c_)), color=col, label=name)
axs[1].set_xlabel("t [min]"); axs[1].set_ylabel("mid-arm T [°C]"); axs[1].set_title("Mid-arm temperature for different materials"); axs[1].legend(fontsize=8)
plt.tight_layout(); plt.show()

alpha_cf = 7.0 / (1600 * 800)
print(f"mid-arm at 120 s: aluminium {float(arm_exact(0.1, 120)):.1f} C, carbon fibre {float(arm_exact(0.1, 120, alpha=alpha_cf)):.1f} C")
print(f"insulated hub: hub-end temperature after 600 s = {UN[-1][-1]:.1f} C")
""")

md(r"""
## 12. Prop-Wash Cooling and the Battery Heatsink Strip
With surface convection the equation is $u_t = \alpha u_{xx} - \beta(u - u_\infty)$, $\beta = hP/(\rho c A)$, and the steady state is a **fin** profile with $m = \sqrt{hP/(kA)}$.

**(a) Motor arm** (16×16 mm square tube, 1 mm wall, $h = 40$ W/(m² K)): steady $u = 25 + 60\,\sinh m(L-x)/\sinh mL$.

**(b) Heatsink strip** (120×20×2 mm aluminium, root bonded to a cell at 55 °C, free tip insulated, $h = 25$ W/(m² K)): steady $u = 25 + 30\cosh m(L-x)/\cosh mL$.
""")
code(r"""
# ---- (a) arm with convection
A_t = 0.016**2 - 0.014**2; P_t = 4*0.016; h_arm = 40.0
beta = h_arm*P_t/(rho_al*c_al*A_t); m = np.sqrt(h_arm*P_t/(k_al*A_t))
print(f"arm: beta = {beta:.5f} 1/s, m = {m:.3f} 1/m, mL = {m*L:.3f}, stability needs 2r + beta dt = {2*r + beta*dt:.4f} <= 1")
Uc = ftcs(u0, r, int(round(1200/dt)), ("D", 85.0), ("D", 25.0), beta_dt=beta*dt, u_inf=25.0, store_every=every)
u_fin = 25 + 60*np.sinh(m*(L - x))/np.sinh(m*L)
print(f"steady mid-arm: FTCS {Uc[-1][20]:.2f} C, analytic {u_fin[20]:.2f} C (no convection: 55 C);  max diff {np.max(np.abs(Uc[-1]-u_fin)):.4f} K")

# ---- (b) battery heatsink strip
Ls, w, th_s, h_s = 0.12, 0.020, 0.002, 25.0
Ac, Ps = w*th_s, 2*(w + th_s)
beta_s = h_s*Ps/(rho_al*c_al*Ac); ms = np.sqrt(h_s*Ps/(k_al*Ac))
Ns = 48; xs_ = np.linspace(0, Ls, Ns + 1); dxs = xs_[1] - xs_[0]; rs = 0.45; dts = rs*dxs**2/alpha
eve = int(round(0.5/dts))
us0 = np.full(Ns + 1, 25.0); us0[0] = 55.0
US = ftcs(us0, rs, int(round(300/dts)), left=("D", 55.0), right=("N", 0.0), beta_dt=beta_s*dts, u_inf=25.0, store_every=eve)
ts = np.arange(US.shape[0])*eve*dts
u_ss = 25 + 30*np.cosh(ms*(Ls - xs_))/np.cosh(ms*Ls)
qf = np.sqrt(h_s*Ps*k_al*Ac)*30*np.tanh(ms*Ls)
print(f"strip: m = {ms:.3f} 1/m, mL = {ms*Ls:.3f}, tip steady {u_ss[-1]:.2f} C (FTCS at 300 s: {US[-1][-1]:.2f} C)")
print(f"heat removed q_f = {qf:.3f} W, fin efficiency = {np.tanh(ms*Ls)/(ms*Ls):.3f}")

fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for col, s in zip(plt.cm.inferno(np.linspace(0.2, 0.8, 3)), (30, 120, 600)):
    j = min(np.argmin(np.abs(t - s)), Uc.shape[0] - 1)
    axs[0].plot(1000*x, Uc[j], color=col, label=f"t = {s} s")
axs[0].plot(1000*x, u_fin, "k:", label="steady fin"); axs[0].set_title("Arm with prop-wash cooling"); axs[0].legend()
for col, s in zip(plt.cm.inferno(np.linspace(0.15, 0.85, 5)), (5, 15, 30, 60, 300)):
    axs[1].plot(1000*xs_, US[np.argmin(np.abs(ts - s))], color=col, label=f"t = {s} s")
axs[1].plot(1000*xs_, u_ss, "k:", label="steady cosh"); axs[1].set_title("Battery heatsink strip"); axs[1].legend(fontsize=8)
cs = axs[2].contourf(1000*xs_, ts[ts <= 200], US[ts <= 200], levels=np.linspace(25, 55, 25), cmap="inferno")
fig.colorbar(cs, ax=axs[2], label="T [°C]", ticks=np.arange(25, 56, 5)); axs[2].set_title("Heatsink space–time heat map")
for a_ in axs: a_.set_xlabel("x [mm]")
axs[0].set_ylabel("T [°C]"); axs[2].set_ylabel("t [s]")
plt.tight_layout(); plt.show()
""")

md(r"""
## 13. Results and Conclusions
* The FTCS scheme $u_i^{n+1} = u_i^n + r(u_{i+1}^n - 2u_i^n + u_{i-1}^n)$ reproduced the hand calculation exactly and the exact Fourier-series solution to within **0.11 K at 10 s, 0.037 K at 30 s** and $10^{-5}$ K at 600 s ($N = 40$, $r = 0.4$, $\Delta t = 0.145$ s); halving $\Delta x$ divided the error by ≈ 4 (second-order convergence).
* **Stability:** runs with $r \le 0.5$ stayed bounded and respected $25 \le T \le 85$ °C; with $r = 0.6$ the saw-tooth mode grew by a factor 1.4 per step and the solution exploded, exactly as the von Neumann factor $G(\pi) = 1 - 4r$ predicts.
* **Aluminium motor arm (motor at 85 °C):** mid-arm 41.3 °C after 1 min and **50.1 °C after 2 min**; within 1 K of the steady 55 °C after ≈ 214 s. Carbon fibre is 12.6 times slower (25.3 °C at 2 min).
* **Prop-wash cooling** ($h$ = 40 W/(m² K)) lowers the steady mid-arm temperature to **36.7 °C**.
* **Battery heatsink strip:** tip 37.3 °C in steady state, **2.35 W** removed, fin efficiency 59 %.
* BTCS and Crank–Nicolson stayed stable at $r = 5$; Crank–Nicolson was the most accurate.

### Exercises
1. Change the motor temperature to 95 °C and the arm length to 150 mm. How do the steady profile and the warm-up time change?
2. Make the motor temperature ramp from 25 to 85 °C over the first 60 s (`u[0]` updated each step) and plot the heat map.
3. Replace the hub condition by a Robin (contact) condition $-k u_x = h_c(u - 25)$ with $h_c = 2000$ W/(m² K) using a ghost node.
4. Implement Crank–Nicolson with an insulated right end and repeat Section 11.
""")

nb["cells"] = cells
nb["metadata"] = {
    "colab": {"provenance": [], "toc_visible": True, "name": "Practical6_Heat_Equation_UAV_Thermal.ipynb"},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, out)
print("notebook written:", out, "with", len(cells), "cells")
