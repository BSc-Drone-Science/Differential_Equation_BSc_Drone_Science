"""Build the Colab notebook for Practical 5 (Simultaneous / coupled linear ODEs) with nbformat."""
import sys
import nbformat as nbf

out = sys.argv[1] if len(sys.argv) > 1 else "Practical5_Coupled_Systems_Drone_Dynamics.ipynb"
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================================
md(r"""
# Practical 5: Solution of Simultaneous Differential Equations
### Solving Coupled Linear Systems & Application to Simplified Multivariable Drone Dynamics

| | |
|---|---|
| **Course** | B.Sc. Drone Science, Semester IV (Minor-6: Practical) |
| **Subject** | BDSFP4P02: Differential Equations |
| **Course Instructor** | Amogh Lanjewar |
| **Tools** | Python 3 · NumPy · SciPy · SymPy · Matplotlib (all pre-installed on Google Colab) |

---

## Aim
1. To write systems of **coupled (simultaneous) linear first-order ODEs** in matrix **state-space form** $\dot{\mathbf X} = A\mathbf X + B\mathbf u(t)$.
2. To solve them **analytically** by the **eigenvalue–eigenvector method** (distinct real, complex and repeated eigenvalues) and by **elimination**, and **numerically** with SciPy's `solve_ivp` and the matrix exponential `expm`, and to verify each against the others.
3. To **classify** the equilibrium (node, saddle, spiral, centre) and draw **phase-plane vector fields (quiver plots)** with trajectories.
4. To simulate (1) a **drone motor's coupled current and RPM** and (2) **coupled UAV longitudinal (speed–pitch) and lateral (sway–roll) states**, plus altitude hold.

> **How to use this notebook:** run the cells from top to bottom with **Shift + Enter** (or *Runtime → Run all*). Read each text cell before the code cell below it. Every line of code is commented. Nothing needs to be installed.
>
> **About the numbers:** the drone and motor parameters ($R = 0.20\,\Omega$, $L = 0.50$ mH, $K = 0.010$ N m/A, …) are **illustrative example values** representative of a small quadcopter with 2212-class motors, not measurements of a particular product. Some hand-calculation examples use rounded "scaled" numbers (e.g. $g\approx10$) so the eigenvalues come out as integers.
""")

md(r"""
## 1. Theory Summary

### 1.1 Coupled equations and state-space form
Two equations are **coupled** when the rate of change of each state depends on the other:

$$\dot x = a\,x + b\,y + f_1(t),\qquad \dot y = c\,x + d\,y + f_2(t).$$

Collecting the states in $\mathbf X = (x, y)^T$ gives the **state-space form**

$$\boxed{\frac{d\mathbf X}{dt} = A\,\mathbf X + B\,\mathbf u(t)},\qquad A = \begin{bmatrix} a & b\\ c & d\end{bmatrix}.$$

The **off-diagonal entries** $b$ and $c$ are the **coupling terms**. Any $n$th-order linear ODE becomes an $n$-state system; e.g. $\ddot x + p\dot x + qx = f$ with $\mathbf X = (x, \dot x)$ has $A = \begin{bmatrix}0 & 1\\ -q & -p\end{bmatrix}$.

### 1.2 Drone examples used here
| Model | State | Matrix $A$ | Coupling |
|---|---|---|---|
| Motor | $(i, \omega)$ | $\begin{bmatrix}-R/L & -K/L\\ K/J & -b/J\end{bmatrix}$ | torque $Ki$, back-EMF $K\omega$ |
| Longitudinal (2-state) | $(u, \theta)$ | $\begin{bmatrix}-1 & -10\\ 0.5 & -3\end{bmatrix}$ | thrust tilt $-g\theta$, speed hold |
| Longitudinal (3-state) | $(u, \theta, q)$ | $\begin{bmatrix}X_u & -g & 0\\ 0&0&1\\ \omega_a^2k_u & -\omega_a^2 & -2\zeta_a\omega_a\end{bmatrix}$ | thrust tilt, speed hold, attitude loop |
| Lateral | $(v, \phi)$ | $\begin{bmatrix}Y_v & g\\ -k_v/\tau_\phi & -1/\tau_\phi\end{bmatrix}$ | thrust tilt $g\phi$, sway hold |
| Vertical | $(z, w)$ | $\begin{bmatrix}0&1\\ -k_p/m & -k_d/m\end{bmatrix}$ | $\dot z = w$, PD thrust |

### 1.3 The eigenvalue–eigenvector method
Trying $\mathbf X = \mathbf v e^{\lambda t}$ in $\dot{\mathbf X} = A\mathbf X$ gives $A\mathbf v = \lambda\mathbf v$: $\lambda$ must be an **eigenvalue** and $\mathbf v$ an **eigenvector**. For $2\times2$:

$$\lambda^2 - \tau\lambda + \Delta = 0,\quad \tau = \operatorname{tr}A,\ \Delta = \det A,\quad \lambda_{1,2} = \tfrac12\big(\tau \pm \sqrt{\tau^2 - 4\Delta}\big).$$

| Case | General solution |
|---|---|
| real, distinct | $\mathbf X = c_1\mathbf v_1e^{\lambda_1t} + c_2\mathbf v_2e^{\lambda_2t}$ |
| complex $\alpha\pm i\beta$, $\mathbf v = \mathbf a + i\mathbf b$ | $\mathbf X = e^{\alpha t}[c_1(\mathbf a\cos\beta t - \mathbf b\sin\beta t) + c_2(\mathbf a\sin\beta t + \mathbf b\cos\beta t)]$ |
| repeated $\lambda$, one $\mathbf v$ | $\mathbf X = c_1\mathbf v e^{\lambda t} + c_2(\mathbf v t + \mathbf w)e^{\lambda t}$, $(A-\lambda I)\mathbf w = \mathbf v$ |

### 1.4 Phase-plane classification (trace–determinant test)
| Condition | Type | Stability |
|---|---|---|
| $\Delta < 0$ | saddle | unstable |
| $\Delta > 0,\ \tau^2 \ge 4\Delta$ | node | stable if $\tau<0$ |
| $\Delta > 0,\ \tau^2 < 4\Delta$ | spiral | stable if $\tau<0$ |
| $\Delta > 0,\ \tau = 0$ | centre | neutrally stable |

**A $2\times2$ system is asymptotically stable iff $\tau < 0$ and $\Delta > 0$** (all eigenvalues have negative real part).

### 1.5 Non-homogeneous systems
$\mathbf X = \mathbf X_h + \mathbf X_p$. For constant input, $\mathbf X_{ss} = -A^{-1}B\mathbf u$. In general
$\mathbf X(t) = e^{At}\mathbf X_0 + \int_0^t e^{A(t-s)}B\mathbf u(s)\,ds$, with the **matrix exponential** $e^{At} = Ve^{\Lambda t}V^{-1}$.
""")

md(r"""
## 2. Algorithm

**Input:** $A$, input $B\mathbf u(t)$, initial state $\mathbf X_0$, time span.

1. **Model** the system in state-space form; identify $A$, $B$, $\mathbf u$, $\mathbf X_0$.
2. **Invariants:** $\tau = \operatorname{tr}A$, $\Delta = \det A$, $D = \tau^2 - 4\Delta$.
3. **Classify** the equilibrium from $(\tau, \Delta, D)$.
4. **Eigen-decomposition:** `lam, V = np.linalg.eig(A)`.
5. **Homogeneous solution:** $\mathbf X_h = V\,\mathrm{diag}(e^{\lambda_k t})\,\mathbf c$ (or the complex / repeated forms).
6. **Particular solution:** $\mathbf X_{ss} = -A^{-1}B\mathbf u$ for constant input (undetermined coefficients otherwise).
7. **Constants:** solve $V\mathbf c = \mathbf X_0 - \mathbf X_p(0)$.
8. **Numerical check:** integrate with `solve_ivp` (and/or `expm`), compare errors.
9. **Plot** time series and a quiver phase portrait with trajectories.
10. **Interpret** eigenvalues: $-1/\mathrm{Re}\,\lambda$ = time constant, $\mathrm{Im}\,\lambda$ = oscillation frequency.

## 3. Flowchart

```
                 ┌──────────────────────────────────────────────┐
                 │ START: dX/dt = A X + B u(t),  X(0) = X0      │
                 └──────────────────────┬───────────────────────┘
                                        ▼
                 ┌──────────────────────────────────────────────┐
                 │ τ = tr A,  Δ = det A,  D = τ² − 4Δ           │
                 │ λ1,2 = (τ ± √D)/2   (np.linalg.eig)          │
                 └──────────────────────┬───────────────────────┘
                                        ▼
                               ◇  sign of D ?  ◇
              D > 0 ┌───────────────────┼───────────────────┐ D = 0
                    ▼                   ▼ D < 0             ▼
   ┌──────────────────────┐ ┌──────────────────────────┐ ┌──────────────────────┐
   │ real distinct λ1,λ2  │ │ complex α ± iβ, v = a+ib │ │ repeated λ: v, and w │
   │ Xh = c1v1e^λ1t+c2v2e^λ2t│ │ Xh = e^αt[c1(a cosβt −  │ │ (A−λI)w = v          │
   │ node or saddle       │ │ b sinβt)+c2(a sinβt+b cosβt)]│ │ Xh=c1ve^λt+c2(vt+w)e^λt│
   └──────────┬───────────┘ └────────────┬─────────────┘ └──────────┬───────────┘
              └──────────────────────────┼──────────────────────────┘
                                         ▼
                              ◇  input u ≡ 0 ?  ◇ ── no ──► Xp = −A⁻¹Bu  (or undet. coeff. / ∫e^{A(t−s)}Bu ds)
                                         │ yes                         │
                                         ▼                             ▼
                 ┌──────────────────────────────────────────────┐◄─────┘
                 │ X = Xh + Xp ;  solve V c = X0 − Xp(0)         │
                 └──────────────────────┬───────────────────────┘
                                        ▼
                 ┌──────────────────────────────────────────────┐
                 │ VERIFY: SymPy substitution, expm, solve_ivp   │
                 └──────────────────────┬───────────────────────┘
                                        ▼
                 ┌──────────────────────────────────────────────┐
                 │ PLOT time series + quiver phase portrait;     │
                 │ CLASSIFY node / saddle / spiral / centre      │
                 └──────────────────────┬───────────────────────┘
                                        ▼
                                     ( END )
```
""")

md(r"""
## 4. Set-up
Import the libraries and set a clean plotting style.
""")
code(r"""
import numpy as np                              # arrays, linear algebra (eig, solve, det)
import sympy as sp                              # symbolic verification
import matplotlib.pyplot as plt                 # plotting
from scipy.integrate import solve_ivp           # adaptive ODE solver (RK45, LSODA, ...)
from scipy.linalg import expm                   # matrix exponential e^{At}

np.set_printoptions(precision=4, suppress=True) # tidy printing of arrays
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
NAVY, ORANGE, TEAL, RED, GREEN, PURPLE = "#12355b", "#e07a1f", "#0f7c8c", "#c0392b", "#2e8b57", "#6c3483"
print("NumPy", np.__version__, "| SymPy", sp.__version__)
""")

md(r"""
## 5. Helper functions
* `classify(A)` – trace–determinant classification of a $2\times2$ matrix.
* `simulate(A, x0, tspan, B, u)` – integrate $\dot{\mathbf X} = A\mathbf X + B\mathbf u(t)$ with `solve_ivp`.
* `eig_solution(A, x0, t)` – analytical solution $\sum_k c_k\mathbf v_k e^{\lambda_k t}$ from NumPy's eigen-decomposition.
* `phase_portrait(ax, A, ...)` – normalised quiver field + trajectories + eigenvector lines.
""")
code(r"""
def classify(A, tol=1e-12):
    # Classify the equilibrium of dX/dt = A X for a 2x2 matrix using trace and determinant
    A = np.asarray(A, float)
    T, D = np.trace(A), np.linalg.det(A)        # trace tau and determinant Delta
    disc = T**2 - 4*D                           # discriminant of lambda^2 - tau*lambda + Delta
    if abs(D) < tol:  return "degenerate (det = 0)"
    if D < 0:         return "saddle point (unstable)"
    if abs(T) < tol:  return "centre (neutrally stable)"
    stab = "stable" if T < 0 else "unstable"
    if abs(disc) < 1e-9: return stab + " improper (degenerate) node"
    return stab + (" node" if disc > 0 else " spiral (focus)")

def simulate(A, x0, tspan, B=None, u=None, n=2000, method="RK45"):
    # Numerically integrate dX/dt = A X + B u(t) with tight tolerances
    A = np.asarray(A, float)
    def rhs(t, x):
        dx = A @ x                              # homogeneous part A X
        if B is not None:
            dx = dx + np.asarray(B, float) @ np.atleast_1d(u(t))   # input part B u(t)
        return dx
    t_eval = np.linspace(tspan[0], tspan[1], n)
    sol = solve_ivp(rhs, tspan, np.asarray(x0, float), t_eval=t_eval,
                    method=method, rtol=1e-10, atol=1e-12)
    return sol.t, sol.y

def eig_solution(A, x0, t):
    # X(t) = sum_k c_k v_k exp(lambda_k t)  (valid when A has n independent eigenvectors)
    lam, V = np.linalg.eig(np.asarray(A, float))
    c = np.linalg.solve(V, np.asarray(x0, float))        # V c = X0
    X = (V * c) @ np.exp(np.outer(lam, t))                # superpose the modes
    return X.real                                         # imaginary parts cancel (round-off only)

def phase_portrait(ax, A, xlim, ylim=None, ics=(), T=6.0, title="", xlabel="$x_1$", ylabel="$x_2$", n=21):
    # Draw a normalised quiver (direction) field, trajectories and real eigenvector lines
    A = np.asarray(A, float); ylim = xlim if ylim is None else ylim
    X, Y = np.meshgrid(np.linspace(-xlim, xlim, n), np.linspace(-ylim, ylim, n))
    U = A[0, 0]*X + A[0, 1]*Y                   # dx1/dt at every grid point
    W = A[1, 0]*X + A[1, 1]*Y                   # dx2/dt at every grid point
    S = np.hypot(U/xlim, W/ylim) + 1e-12        # speed in scaled axes (for normalising)
    ax.quiver(X, Y, U/S, W/S, np.log(S), cmap="Blues", alpha=0.75, angles="xy",
              scale=n*1.4, scale_units="width", width=0.004)
    for x0 in ics:                              # trajectories from each initial state
        _, y = simulate(A, x0, (0, T), n=800)
        ax.plot(y[0], y[1], color=NAVY, lw=1.5)
        ax.plot(*x0, "o", color=ORANGE, ms=4)
    lam, V = np.linalg.eig(A)
    if np.all(np.abs(lam.imag) < 1e-12):        # straight-line (eigenvector) solutions
        for k in range(2):
            d = V[:, k].real; d = d/np.max(np.abs(d/[xlim, ylim]))
            ax.plot([-d[0], d[0]], [-d[1], d[1]], "--", lw=1.8,
                    color=RED if lam[k].real > 0 else GREEN, label=f"$\\lambda$={lam[k].real:.3g}")
        ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(-xlim, xlim); ax.set_ylim(-ylim, ylim)
    ax.axhline(0, color="grey", lw=0.6); ax.axvline(0, color="grey", lw=0.6)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)

def ring(k, rx, ry=None):
    # k initial states on an ellipse of semi-axes rx, ry
    a = np.linspace(0, 2*np.pi, k, endpoint=False) + 0.2
    return [(rx*np.cos(q), (ry or rx)*np.sin(q)) for q in a]

print(classify([[-1, -10], [0.5, -3]]))          # quick test: speed-hold drone
""")

md(r"""
## 6. Prerequisite check: eigenvalues and eigenvectors with NumPy
For $A = \begin{bmatrix}2&1\\1&2\end{bmatrix}$ we expect $\lambda = 3$ with $\mathbf v \parallel (1,1)$ and $\lambda = 1$ with $\mathbf v \parallel (1,-1)$. NumPy returns **unit-length** eigenvectors in the **columns** of `V`, in no particular order or sign.
""")
code(r"""
A = np.array([[2.0, 1.0], [1.0, 2.0]])
lam, V = np.linalg.eig(A)                       # eigenvalues and eigenvectors (columns)
print("eigenvalues:", lam)
for k in range(2):
    v = V[:, k]
    print(f"lambda = {lam[k]:.0f}: v = {v},  A v - lambda v = {A @ v - lam[k]*v}")   # should be ~0
print("trace =", np.trace(A), "= sum of eigenvalues =", lam.sum())
print("det   =", round(np.linalg.det(A), 12), "= product of eigenvalues =", lam.prod())
""")

md(r"""
## 7. Elimination vs eigenvectors: $\dot x = 4x - 2y,\ \dot y = x + y$, $x(0)=1,\ y(0)=2$
**Elimination:** $y = 2x - \tfrac12\dot x \Rightarrow \ddot x - 5\dot x + 6x = 0 \Rightarrow x = C_1e^{2t} + C_2e^{3t}$, $y = C_1e^{2t} + \tfrac12C_2e^{3t}$, $C_1 = 3$, $C_2 = -2$.

**Eigenvectors:** $\lambda = 2$, $\mathbf v_1 = (1,1)$; $\lambda = 3$, $\mathbf v_2 = (2,1)$; $c_1 = 3$, $c_2 = -1$.

Both give $x = 3e^{2t} - 2e^{3t}$, $y = 3e^{2t} - e^{3t}$. We check symbolically and numerically.
""")
code(r"""
t = sp.symbols("t")
x, y = sp.Function("x"), sp.Function("y")
# SymPy solves the coupled system directly
sol = sp.dsolve([sp.Eq(x(t).diff(t), 4*x(t) - 2*y(t)), sp.Eq(y(t).diff(t), x(t) + y(t))],
                [x(t), y(t)], ics={x(0): 1, y(0): 2})
print(sol)

A = np.array([[4.0, -2.0], [1.0, 1.0]])
tt = np.linspace(0, 1.2, 241)
X_formula = np.vstack([3*np.exp(2*tt) - 2*np.exp(3*tt), 3*np.exp(2*tt) - np.exp(3*tt)])
X_eig = eig_solution(A, [1, 2], tt)             # NumPy eigen-decomposition
_, X_num = simulate(A, [1, 2], (0, 1.2), n=241) # solve_ivp
print("max |eig - formula|      =", np.abs(X_eig - X_formula).max())
print("max |solve_ivp - formula| =", np.abs(X_num - X_formula).max())
assert np.allclose(X_eig, X_formula) and np.allclose(X_num, X_formula, atol=1e-6)

plt.figure(figsize=(7, 3.5))
plt.plot(tt, X_formula[0], color=NAVY, label="$x(t)$"); plt.plot(tt, X_formula[1], color=ORANGE, label="$y(t)$")
plt.plot(tt[::12], X_num[0][::12], "o", mfc="white", color=NAVY, label="solve_ivp")
plt.plot(tt[::12], X_num[1][::12], "s", mfc="white", color=ORANGE)
plt.xlabel("t"); plt.legend(); plt.title("Distinct real eigenvalues 2 and 3: " + classify(A)); plt.show()
""")

md(r"""
## 8. The three eigenvalue cases
### 8.1 Complex eigenvalues: the speed-hold drone $A = \begin{bmatrix}-1&-10\\0.5&-3\end{bmatrix}$
$\lambda = -2 \pm 2i$, $\mathbf v = (10,\ 1-2i) = \mathbf a + i\mathbf b$ with $\mathbf a = (10, 1)$, $\mathbf b = (0, -2)$. For a 2 m/s gust, $u(0)=2,\ \theta(0)=0$:
$u = e^{-2t}(2\cos2t + \sin2t)$, $\theta = \tfrac12 e^{-2t}\sin2t$.
""")
code(r"""
A_long = np.array([[-1.0, -10.0], [0.5, -3.0]])   # x = [u (m/s), theta (rad)]
lam, V = np.linalg.eig(A_long)
print("eigenvalues:", lam, "->", classify(A_long))
v = V[:, 0] / V[0, 0] * 10                        # scale eigenvector so first entry = 10
print("eigenvector scaled:", v, "  (expected (10, 1 -/+ 2i))")

tt = np.linspace(0, 4, 400)
u_ex = np.exp(-2*tt)*(2*np.cos(2*tt) + np.sin(2*tt))
th_ex = 0.5*np.exp(-2*tt)*np.sin(2*tt)
_, X = simulate(A_long, [2, 0], (0, 4), n=400)
print("max error u:", np.abs(X[0]-u_ex).max(), " theta:", np.abs(X[1]-th_ex).max())
k = np.argmax(X[1]); print(f"peak pitch {np.degrees(X[1][k]):.2f} deg at t = {tt[k]:.3f} s (theory pi/8 = {np.pi/8:.3f} s)")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].plot(tt, X[0], color=NAVY, label="u (m/s)"); ax[0].plot(tt, np.degrees(X[1]), color=ORANGE, label="theta (deg)")
ax[0].plot(tt, np.sqrt(5)*np.exp(-2*tt), ":", color="grey", label="envelope $\\sqrt{5}e^{-2t}$")
ax[0].set_xlabel("t (s)"); ax[0].legend(); ax[0].set_title("time series")
phase_portrait(ax[1], A_long, 2.5, 0.3, ics=ring(8, 2.3, 0.28), T=4, title="stable spiral",
               xlabel="u (m/s)", ylabel="theta (rad)")
plt.tight_layout(); plt.show()
""")

md(r"""
### 8.2 Repeated eigenvalue: altitude hold $\dot z = w$, $\dot w = -4z - 4w$
($m = 1.5$ kg, $k_p = 6$ N/m, $k_d = 6$ N s/m.) $\lambda = -2$ (double), $\mathbf v = (1,-2)$, generalised eigenvector $\mathbf w = (0,1)$. From $z(0)=1,\ w(0)=0$: $z = (1+2t)e^{-2t}$, $w = -4te^{-2t}$.
NumPy's `eig` returns two (almost) parallel eigenvectors here, so the modal formula of Section 5 must **not** be used; `expm` and `solve_ivp` still work.
""")
code(r"""
m, kp, kd = 1.5, 6.0, 6.0
A_alt = np.array([[0.0, 1.0], [-kp/m, -kd/m]])
print("A =", A_alt.tolist(), " eigenvalues:", np.linalg.eigvals(A_alt), "->", classify(A_alt))
tt = np.linspace(0, 4, 400)
z_ex, w_ex = (1 + 2*tt)*np.exp(-2*tt), -4*tt*np.exp(-2*tt)
X_expm = np.array([expm(A_alt*s) @ np.array([1.0, 0.0]) for s in tt]).T   # e^{At} X0
print("max |expm - exact| =", np.abs(X_expm - np.vstack([z_ex, w_ex])).max())

# SymPy: confirm the repeated-root solution satisfies the system
ts = sp.symbols("t")
Xs = sp.Matrix([(1 + 2*ts)*sp.exp(-2*ts), -4*ts*sp.exp(-2*ts)])
print("residual:", sp.simplify(Xs.diff(ts) - sp.Matrix([[0, 1], [-4, -4]])*Xs).T, " X(0) =", Xs.subs(ts, 0).T)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].plot(tt, z_ex, color=NAVY, label="z (m)"); ax[0].plot(tt, w_ex, color=ORANGE, label="w (m/s)")
ax[0].set_xlabel("t (s)"); ax[0].legend(); ax[0].set_title("altitude hold, repeated root -2")
phase_portrait(ax[1], A_alt, 2, ics=ring(12, 2), T=5, title="improper node", xlabel="z (m)", ylabel="w (m/s)")
plt.tight_layout(); plt.show()
""")

md(r"""
## 9. Gallery of phase portraits (quiver plots)
The six generic types. Arrows are normalised (colour = speed); dashed lines are real eigenvectors (green decaying, red growing).
""")
code(r"""
gallery = [("Stable node",     [[-3, 0], [0, -1]],   ring(12, 2.0), 3.0),
           ("Unstable node",   [[2, 1], [1, 2]],     ring(12, 0.3), 0.4),
           ("Saddle point",    [[1, 2], [2, 1]],     [(2, -1.7), (-2, 1.7), (1.7, -2), (-1.7, 2), (0.3, -0.35), (-0.3, 0.35)], 1.5),
           ("Stable spiral",   [[-0.5, 2], [-2, -0.5]], ring(8, 2.0), 5.0),
           ("Unstable spiral", [[0.3, 2], [-2, 0.3]],   ring(6, 0.3), 3.0),
           ("Centre",          [[0, 2], [-2, 0]],    [(r, 0) for r in (0.5, 1, 1.5, 2)], 3.2)]
fig, axs = plt.subplots(2, 3, figsize=(14, 9))
for ax, (name, A, ics, T) in zip(axs.flat, gallery):
    A = np.array(A, float)
    phase_portrait(ax, A, 2.2, ics=ics, T=T, title=f"{name}\n$\\lambda$ = {np.round(np.linalg.eigvals(A), 3)}")
    print(f"{name:16s} tr = {np.trace(A):5.2f}  det = {np.linalg.det(A):5.2f}  -> {classify(A)}")
plt.tight_layout(); plt.show()
""")

md(r"""
## 10. Drone example 1: coupled motor current and RPM
$$L\frac{di}{dt} = V - Ri - K\omega,\qquad J\frac{d\omega}{dt} = Ki - b\omega - \tau_L
\quad\Longrightarrow\quad
\frac{d}{dt}\begin{bmatrix}i\\\omega\end{bmatrix} = \begin{bmatrix}-R/L & -K/L\\ K/J & -b/J\end{bmatrix}\begin{bmatrix}i\\\omega\end{bmatrix} + \begin{bmatrix}1/L & 0\\0 & -1/J\end{bmatrix}\begin{bmatrix}V\\\tau_L\end{bmatrix}$$
Current makes torque ($Ki$) and speed makes back-EMF ($K\omega$): the off-diagonal terms. Illustrative 2212-class values, 3S battery $V = 11.1$ V.
""")
code(r"""
R, L, K, J, b, V = 0.20, 0.50e-3, 0.010, 2.0e-5, 1.0e-5, 11.1   # ohm, H, N m/A (= V s/rad), kg m^2, N m s/rad, V
A_m = np.array([[-R/L, -K/L],
                [ K/J, -b/J]])                   # system matrix
B_m = np.array([[1/L, 0.0],
                [0.0, -1/J]])                    # inputs u = [V, tau_L]
lam_m = np.linalg.eigvals(A_m)
print("A =\n", A_m)
print("eigenvalues (1/s):", np.sort(lam_m.real), "->", classify(A_m))
print("time constants (ms):", np.sort(-1000/lam_m.real))

# steady state X_ss = -A^{-1} B u  for no load and for a 0.02 N m propeller load
for tauL in (0.0, 0.02):
    xss = -np.linalg.solve(A_m, B_m @ np.array([V, tauL]))
    print(f"tau_L = {tauL:4.2f} N m: i_ss = {xss[0]:.3f} A, omega_ss = {xss[1]:.1f} rad/s = {xss[1]*60/(2*np.pi):.0f} rpm")
w_formula = K*V/(R*b + K**2)                    # hand formula for no-load speed
print("hand formula omega_ss =", round(w_formula, 2), "rad/s")
""")
code(r"""
# start-up from rest, then a load-torque step of 0.02 N m at t = 0.3 s
tau_L = lambda t: 0.02 if t >= 0.3 else 0.0
tt, X = simulate(A_m, [0, 0], (0, 0.6), B=B_m, u=lambda t: [V, tau_L(t)], n=6001, method="LSODA")
i_t, w_t = X
k = np.argmax(i_t[tt < 0.3])
rpm = w_t*60/(2*np.pi)
t95 = tt[np.argmax(w_t > 0.95*w_formula)]
print(f"inrush peak current {i_t[k]:.2f} A at {tt[k]*1000:.2f} ms;  95% speed reached at {t95*1000:.1f} ms")
assert abs(i_t[k] - 48.53) < 0.05 and abs(w_t[2999] - w_formula) < 1.0

fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
ax[0].plot(tt*1000, i_t, color=RED); ax[0].set_ylabel("current i (A)")
ax[0].axvline(300, ls=":", color="grey"); ax[0].set_title("Drone motor: start-up at 11.1 V, load step at 300 ms")
ax[1].plot(tt*1000, rpm, color=NAVY); ax[1].set_ylabel("speed (rpm)"); ax[1].set_xlabel("time (ms)")
ax[1].axhline(w_formula*60/(2*np.pi), ls="--", color="grey")
plt.tight_layout(); plt.show()
""")
md(r"""
**Motor phase portrait.** We plot the vector field in the $(i,\omega)$ plane around the 11.1 V equilibrium. Because current changes ~14× faster than speed (eigenvalues −373 and −27 s⁻¹), trajectories first move almost horizontally, then slide along the slow eigen-direction.
""")
code(r"""
xss = -np.linalg.solve(A_m, B_m @ np.array([V, 0.0]))     # equilibrium at 11.1 V, no load
I, Wg = np.meshgrid(np.linspace(-5, 55, 23), np.linspace(-100, 1200, 23))
dI = A_m[0, 0]*(I - xss[0]) + A_m[0, 1]*(Wg - xss[1])     # di/dt on the grid
dW = A_m[1, 0]*(I - xss[0]) + A_m[1, 1]*(Wg - xss[1])     # domega/dt on the grid
S = np.hypot(dI/60, dW/1300) + 1e-12                      # normalise in scaled axes
plt.figure(figsize=(7, 5.5))
plt.quiver(I, Wg, dI/60/S, dW/1300/S, np.log(S), cmap="Blues", alpha=0.7, width=0.004)
for x0 in [(0, 0), (40, 0), (0, 600), (50, 1150), (10, 1150), (50, 300)]:
    _, Y = simulate(A_m, x0, (0, 0.4), B=B_m, u=lambda t: [V, 0], n=4000, method="LSODA")
    plt.plot(Y[0], Y[1], color=NAVY, lw=1.6); plt.plot(*x0, "o", color=ORANGE)
plt.plot(*xss, "*", color=RED, ms=15, label=f"equilibrium ({xss[0]:.2f} A, {xss[1]:.0f} rad/s)")
plt.xlim(-5, 55); plt.ylim(-100, 1200); plt.xlabel("current i (A)"); plt.ylabel("speed omega (rad/s)")
plt.legend(loc="center right"); plt.title("Motor phase plane: stable node with two time scales"); plt.show()
""")

md(r"""
## 11. Drone example 2: coupled UAV longitudinal states
### 11.1 Two-state speed–pitch model and the effect of a sign error
Correct gain: $A = \begin{bmatrix}-1&-10\\0.5&-3\end{bmatrix}$ (stable spiral). Sign error: $a_{21} = -0.5$ gives $\lambda = -2\pm\sqrt6$ (saddle).
""")
code(r"""
A_bad = np.array([[-1.0, -10.0], [-0.5, -3.0]])
print("correct  :", np.linalg.eigvals(A_long), classify(A_long))
print("sign err :", np.linalg.eigvals(A_bad), classify(A_bad),
      f"| doubling time = {np.log(2)/np.max(np.linalg.eigvals(A_bad).real):.2f} s")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
phase_portrait(ax[0], A_long, 3, 0.3, ics=ring(10, 2.8, 0.28), T=4, title="correct gain +0.5: stable spiral",
               xlabel="u (m/s)", ylabel="theta (rad)")
phase_portrait(ax[1], A_bad, 3, 0.3, ics=[(2.5, -0.2), (-2.5, 0.2), (1, -0.3), (-1, 0.3), (2.8, -0.25), (-2.8, 0.25)],
               T=3, title="sign error -0.5: saddle", xlabel="u (m/s)", ylabel="theta (rad)")
plt.tight_layout(); plt.show()
""")
md(r"""
### 11.2 Three-state model $(u, \theta, q)$
$$\dot u = X_u u - g\theta,\quad \dot\theta = q,\quad \dot q = \omega_a^2(k_u u - \theta) - 2\zeta_a\omega_a q$$
with $X_u = -0.30$ s⁻¹, $\omega_a = 6$ rad/s, $\zeta_a = 0.7$, $k_u = 0.05$ rad s/m, $g = 9.81$ m/s². Response to a 3 m/s headwind gust, with and without the speed-hold coupling $k_u$.
""")
code(r"""
def long3_A(Xu=-0.30, wa=6.0, za=0.70, ku=0.05, g=9.81):
    # 3-state linearised longitudinal model, x = [u, theta, q]
    return np.array([[Xu, -g, 0.0],
                     [0.0, 0.0, 1.0],
                     [wa**2*ku, -wa**2, -2*za*wa]])
A3, A3_0 = long3_A(), long3_A(ku=0.0)
lam3, V3 = np.linalg.eig(A3)
print("A =\n", A3)
print("eigenvalues with speed hold :", lam3)
print("eigenvalues attitude only   :", np.linalg.eigvals(A3_0))
print("characteristic polynomial   :", np.round(np.poly(A3), 4))     # [1, 8.7, 38.52, 28.458]
assert np.all(lam3.real < 0)                                         # stable

tt, X3 = simulate(A3, [3, 0, 0], (0, 6), n=1200)
_, X30 = simulate(A3_0, [3, 0, 0], (0, 6), n=1200)
k = np.argmax(X3[1]); print(f"max pitch {np.degrees(X3[1][k]):.2f} deg at {tt[k]:.3f} s")
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for j, (lab, col, sc) in enumerate([("u (m/s)", NAVY, 1), ("theta (deg)", ORANGE, 180/np.pi), ("q (deg/s)", TEAL, 180/np.pi)]):
    ax[j].plot(tt, X3[j]*sc, color=col, label="with speed hold")
    ax[j].plot(tt, X30[j]*sc, "--", color="grey", label="attitude hold only")
    ax[j].set_title(lab); ax[j].set_xlabel("t (s)")
ax[0].legend(); plt.tight_layout(); plt.show()
""")

md(r"""
## 12. Drone example 3: coupled lateral (sway–roll) states
$\dot v = Y_v v + g\phi$, $\dot\phi = -(\phi + k_v v)/\tau_\phi$ with $Y_v = -0.30$, $\tau_\phi = 0.20$ s, $k_v = 0.10$.
""")
code(r"""
Yv, tau_phi, kv, g = -0.30, 0.20, 0.10, 9.81
A_lat = np.array([[Yv, g], [-kv/tau_phi, -1/tau_phi]])
lam_l, V_l = np.linalg.eig(A_lat)
print("A =", A_lat.tolist(), "| eigenvalues:", lam_l, "->", classify(A_lat))
print("eigenvectors scaled to v = 1:\n", V_l / V_l[0])
print("spiral threshold on kv:", (A_lat.trace()**2 - 4*1.5) / (4*g/tau_phi))   # D(kv) = 22.09 - 196.2 kv

tt, XL = simulate(A_lat, [2, 0], (0, 4), n=800)
k = np.argmin(XL[1]); print(f"min roll {np.degrees(XL[1][k]):.2f} deg at {tt[k]:.3f} s")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
ax[0].plot(tt, XL[0], color=NAVY, label="sway v (m/s)"); ax[0].plot(tt, np.degrees(XL[1])/10, color=ORANGE, label="roll phi (deg/10)")
ax[0].legend(); ax[0].set_xlabel("t (s)"); ax[0].set_title("2 m/s side gust")
phase_portrait(ax[1], A_lat, 2.5, 0.8, ics=ring(12, 2.4, 0.75), T=5, title="stable node", xlabel="v (m/s)", ylabel="phi (rad)")
plt.tight_layout(); plt.show()
""")

md(r"""
## 13. Altitude hold: how the derivative gain moves the eigenvalues
""")
code(r"""
plt.figure(figsize=(8, 3.8))
for kd_, col in [(2.0, RED), (6.0, NAVY), (12.0, PURPLE)]:
    A_ = np.array([[0.0, 1.0], [-6.0/1.5, -kd_/1.5]])
    tt, Z = simulate(A_, [1, 0], (0, 5), n=500)
    plt.plot(tt, Z[0], color=col, label=f"kd = {kd_:g}: lambda = {np.round(np.linalg.eigvals(A_), 3)}  ({classify(A_)})")
plt.axhline(0, color="grey", lw=0.6); plt.legend(fontsize=8); plt.xlabel("t (s)"); plt.ylabel("z (m)")
plt.title("Altitude error after a 1 m disturbance"); plt.show()
""")

md(r"""
## 14. Non-homogeneous systems: steady state, periodic gust and the matrix exponential
### 14.1 Scaled motor switched on: $\dot{\mathbf X} = \begin{bmatrix}-10&-5\\4&-1\end{bmatrix}\mathbf X + \begin{bmatrix}10\\0\end{bmatrix}$, $\mathbf X(0) = \mathbf 0$
Hand solution: $i = \tfrac13 + 8e^{-5t} - \tfrac{25}{3}e^{-6t}$, $\omega = \tfrac43 - 8e^{-5t} + \tfrac{20}{3}e^{-6t}$.
""")
code(r"""
A_s, f_s = np.array([[-10.0, -5.0], [4.0, -1.0]]), np.array([10.0, 0.0])
X_ss = -np.linalg.solve(A_s, f_s)               # steady state -A^{-1} f
print("X_ss =", X_ss, "(expected [1/3, 4/3])")
tt = np.linspace(0, 1.5, 301)
X_hand = np.vstack([1/3 + 8*np.exp(-5*tt) - 25/3*np.exp(-6*tt), 4/3 - 8*np.exp(-5*tt) + 20/3*np.exp(-6*tt)])
# variation-of-constants with expm: X(t) = X_ss + e^{At}(X0 - X_ss)
X_expm = np.array([X_ss + expm(A_s*s) @ (np.zeros(2) - X_ss) for s in tt]).T
_, X_num = simulate(A_s, [0, 0], (0, 1.5), B=np.eye(2), u=lambda t: f_s, n=301)
print("max |expm - hand| =", np.abs(X_expm - X_hand).max(), "| max |solve_ivp - hand| =", np.abs(X_num - X_hand).max())
assert np.allclose(X_expm, X_hand) and np.allclose(X_num, X_hand, atol=1e-7)
plt.figure(figsize=(7.5, 3.5))
plt.plot(tt, X_hand[0], color=RED, label="i(t)"); plt.plot(tt, X_hand[1], color=NAVY, label="omega(t)")
plt.axhline(1/3, ls=":", color=RED); plt.axhline(4/3, ls=":", color=NAVY)
plt.legend(); plt.xlabel("t"); plt.title("Scaled motor: current overshoots, speed rises smoothly"); plt.show()
""")
md(r"""
### 14.2 Altitude hold in a periodic gust: $\dot z = w$, $\dot w = -4z - 4w + \cos 2t$
Undetermined coefficients give $z_p = \tfrac18\sin 2t$, $w_p = \tfrac14\cos 2t$; the transient dies out.
""")
code(r"""
tt, Xf = simulate(A_alt, [0.5, 0], (0, 10), B=np.array([[0.0], [1.0]]), u=lambda t: [np.cos(2*t)], n=1000)
zp = np.sin(2*tt)/8
print("late-time |z - z_p| (t > 8 s):", np.abs(Xf[0][tt > 8] - zp[tt > 8]).max())
plt.figure(figsize=(8.5, 3.6))
plt.plot(tt, Xf[0], color=NAVY, label="z(t)"); plt.plot(tt, zp, "--", color=ORANGE, label="z_p = sin(2t)/8")
plt.plot(tt, Xf[0] - zp, ":", color="grey", label="transient"); plt.legend(); plt.xlabel("t (s)"); plt.show()
""")

md(r"""
## 15. Verification: closed form vs `expm` vs `solve_ivp`
For $A = \begin{bmatrix}0&1\\-2&-3\end{bmatrix}$: $e^{At} = \begin{bmatrix}2e^{-t}-e^{-2t} & e^{-t}-e^{-2t}\\ -2e^{-t}+2e^{-2t} & -e^{-t}+2e^{-2t}\end{bmatrix}$.
""")
code(r"""
A = np.array([[0.0, 1.0], [-2.0, -3.0]])
E = lambda t: np.array([[2*np.exp(-t) - np.exp(-2*t), np.exp(-t) - np.exp(-2*t)],
                        [-2*np.exp(-t) + 2*np.exp(-2*t), -np.exp(-t) + 2*np.exp(-2*t)]])
print("e^A (formula):\n", E(1.0)); print("e^A (scipy expm):\n", expm(A))
tt = np.linspace(0, 5, 101); x0 = np.array([1.0, 0.0])
Xe = np.array([E(s) @ x0 for s in tt]).T
Xa = np.array([expm(A*s) @ x0 for s in tt]).T
_, Xn = simulate(A, x0, (0, 5), n=101)
err_a, err_n = np.abs(Xa - Xe).max(), np.abs(Xn - Xe).max()
print(f"max |expm - exact| = {err_a:.2e},  max |solve_ivp - exact| = {err_n:.2e}")
assert err_a < 1e-12 and err_n < 1e-8

# symbolic check of the speed-hold solution
ts = sp.symbols("t")
Xs = sp.Matrix([sp.exp(-2*ts)*(2*sp.cos(2*ts) + sp.sin(2*ts)), sp.exp(-2*ts)*sp.sin(2*ts)/2])
As = sp.Matrix([[-1, -10], [sp.Rational(1, 2), -3]])
print("speed-hold residual:", sp.simplify(Xs.diff(ts) - As*Xs).T, " X(0):", Xs.subs(ts, 0).T)
print("ALL VERIFICATION CHECKS PASSED")
""")

md(r"""
## 16. Gain study and root locus of the speed-hold loop
$A(k_1) = \begin{bmatrix}-1&-10\\k_1&-3\end{bmatrix}$: $\tau = -4$, $\Delta = 3 + 10k_1$, $D = 4 - 40k_1$. Stable for $k_1 > -0.3$, spiral for $k_1 > 0.1$.
""")
code(r"""
print(f"{'k1':>6} {'det':>7} {'D':>7}   eigenvalues               type")
for k1 in (-0.5, -0.3, 0.0, 0.1, 0.5, 1.0):
    A_k = np.array([[-1.0, -10.0], [k1, -3.0]])
    print(f"{k1:6.2f} {np.linalg.det(A_k):7.2f} {4 - 40*k1:7.2f}   {str(np.round(np.linalg.eigvals(A_k), 3)):24s} {classify(A_k)}")
ks = np.linspace(-0.5, 2, 300)
L = np.array([np.linalg.eigvals(np.array([[-1.0, -10.0], [k1, -3.0]])) for k1 in ks])
plt.figure(figsize=(6.5, 4.5))
sc = plt.scatter(L.real.ravel(), L.imag.ravel(), c=np.repeat(ks, 2), cmap="viridis", s=8)
plt.colorbar(sc, label="k1"); plt.axvline(0, color=RED, lw=1)
plt.xlabel("Re lambda"); plt.ylabel("Im lambda"); plt.title("Root locus of the speed-hold gain k1"); plt.show()
""")

md(r"""
## 17. Results and Conclusions
* Coupled linear ODEs were written as $\dot{\mathbf X} = A\mathbf X + B\mathbf u$; the eigenvalues of $A$ decided every response. Elimination, the eigenvector method, SymPy, `expm` and `solve_ivp` all agreed (errors ≤ $10^{-8}$).
* **Motor (illustrative 2212-class):** $\lambda = -27.33$ and $-373.17$ s⁻¹ (time constants 36.6 ms mechanical and 2.68 ms electrical), stable node; inrush peak **48.5 A at 7.6 ms**, no-load speed **1088 rad/s ≈ 10 392 rpm** ($i_{ss} = 1.09$ A); a 0.02 N m load gives 3.05 A and ≈ 10 017 rpm.
* **Longitudinal 2-state:** $\lambda = -2 \pm 2i$, stable spiral; a 2 m/s gust gives a peak pitch of 9.2° at 0.39 s. Reversing one gain makes a **saddle** ($+0.449$, $-4.449$ s⁻¹).
* **Longitudinal 3-state:** $\lambda = -0.904,\ -3.898 \pm 4.035i$; the speed-hold coupling moves the slow speed mode from −0.30 to −0.90 s⁻¹; peak pitch 7.5° at 0.56 s after a 3 m/s gust.
* **Lateral:** $\lambda = -1.864, -3.436$, stable node; minimum roll −8.1° at 0.39 s after a 2 m/s side gust.
* **Altitude hold** ($k_d = 6$): repeated eigenvalue −2, the fastest non-oscillatory return.

### Exercises
1. Double the motor inductance $L$. How do the eigenvalues and the inrush peak change?
2. Find $k_v$ for which the lateral model has a repeated eigenvalue, and simulate it.
3. Add a first-order motor lag to the altitude model (a $3\times3$ system) and study stability as the lag grows.
4. Apply a voltage ramp $V(t) = 11.1\min(1, t/0.05)$ to the motor and compare the peak current.
""")

nb["cells"] = cells
nb["metadata"] = {
    "colab": {"provenance": [], "toc_visible": True, "name": "Practical5_Coupled_Systems_Drone_Dynamics.ipynb"},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, out)
print("notebook written:", out, "with", len(cells), "cells")
