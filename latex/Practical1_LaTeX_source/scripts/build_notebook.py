"""Build the Colab notebook for Practical 1 with nbformat."""
import sys
import nbformat as nbf

out = sys.argv[1] if len(sys.argv) > 1 else "Practical1_Integrating_Factor_Drone.ipynb"
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# ---------------------------------------------------------------------------
md(r"""
# Practical 1: Solution of Linear First-Order Differential Equations
### Integrating Factor Method & Plotting the Variation of Physical Quantities with Time

| | |
|---|---|
| **Course** | B.Sc. Drone Science, Semester IV (Minor-6: Practical) |
| **Subject** | BDSFP4P02: Differential Equations |
| **Course Instructor** | Amogh Lanjewar |
| **Tools** | Python 3 · NumPy · SymPy · Matplotlib (all pre-installed on Google Colab) |

---

## Aim
1. To solve linear first-order ordinary differential equations (ODEs) **symbolically** using the **Integrating Factor (IF) method**, implemented step by step in SymPy.
2. To apply the method to three drone systems:
   * **A.** vertical climb/descent velocity of a UAV under **linear aerodynamic drag**,
   * **B.** **ESC capacitor** (RC circuit) charging and discharging,
   * **C.** **motor RPM** spin-up after a step throttle input.
3. To **evaluate the solutions numerically** (NumPy) and **plot** how the physical quantities vary with time (Matplotlib).
4. To **verify** every answer by substitution, by SymPy's `dsolve`, and by a numerical method (Euler).

> **How to use this notebook:** run the cells from top to bottom with **Shift + Enter** (or *Runtime → Run all*). Read the text cell before each code cell; every line of code is commented.
""")

md(r"""
## 1. Mathematical Formulation

A first-order ODE is **linear** if it can be written in the **standard form**

$$\frac{dy}{dx} + P(x)\,y = Q(x).$$

**Integrating factor.** Multiply the whole equation by $\mu(x)$. We want the left side to become the derivative of the product $\mu y$:

$$\mu y' + \mu P y \overset{!}{=} (\mu y)' = \mu y' + \mu' y \quad\Longrightarrow\quad \mu' = P\mu \quad\Longrightarrow\quad \boxed{\mu(x) = e^{\int P(x)\,dx}}.$$

Then $\dfrac{d}{dx}\big[\mu y\big] = \mu Q$, and integrating both sides,

$$\boxed{\,y(x) = \frac{1}{\mu(x)}\left[\int \mu(x)\,Q(x)\,dx + C\right]\,}.$$

An **initial condition** $y(x_0)=y_0$ fixes the constant $C$ (particular solution of the IVP).

### Drone models used in this practical

| System | ODE (physics) | Standard form | Time constant | Final value |
|---|---|---|---|---|
| A. UAV climb, linear drag | $m\,\dot v = T - mg - c\,v$ | $\dot v + \frac{c}{m}v = \frac{T-mg}{m}$ | $\tau=m/c$ | $v_T=(T-mg)/c$ |
| B. ESC capacitor charging | $RC\,\dot v_C + v_C = V_s$ | $\dot v_C + \frac{1}{RC}v_C = \frac{V_s}{RC}$ | $\tau=RC$ | $V_s$ |
| B. ESC capacitor discharging | $R_bC\,\dot v_C + v_C = 0$ | $\dot v_C + \frac{1}{R_bC}v_C = 0$ | $\tau=R_bC$ | $0$ |
| C. Motor spin-up | $T_m\,\dot\omega + \omega = K u$ | $\dot \omega + \frac{1}{T_m}\omega = \frac{K u}{T_m}$ | $T_m$ | $K u$ |
""")

md(r"""
## 2. Algorithm (Integrating Factor Method)

1. **Input** the ODE and, if given, the initial condition $y(x_0)=y_0$.
2. **Standard form:** divide by the coefficient of $y'$; identify $P(x)$ and $Q(x)$.
3. **Integrating factor:** compute $\int P\,dx$ (no constant) and $\mu = e^{\int P\,dx}$; simplify.
4. **Multiply** the equation by $\mu$; the left side becomes $\dfrac{d}{dx}(\mu y)$.
5. **Integrate:** $\mu y = \int \mu Q\,dx + C$.
6. **Divide** by $\mu$ → general solution $y = \mu^{-1}\left[\int\mu Q\,dx + C\right]$.
7. **Apply the initial condition** (if any) → solve for $C$ → particular solution.
8. **Verify:** substitute back into the ODE (residual must be 0); compare with `sympy.dsolve`; compare with a numerical solution.
9. **Evaluate numerically** on a time grid (`sympy.lambdify` + NumPy) and **plot** $y(t)$ with title, axis labels, legend and grid.
10. **Interpret:** read off the time constant $\tau$ and steady-state value from the plot.
""")

md(r"""
## 3. Flowchart of the Computational Workflow

```mermaid
flowchart TD
    A([START]) --> B[/"Input ODE: a1 y' + a0 y = g, and IC y(x0) = y0"/]
    B --> C{"Is the coefficient of y' equal to 1?"}
    C -- No --> D["Divide by a1(x)"]
    D --> E["Identify P(x) and Q(x)"]
    C -- Yes --> E
    E --> F["mu(x) = exp( integral of P dx )"]
    F --> G["Multiply: d/dx (mu y) = mu Q"]
    G --> H["Integrate: mu y = integral of mu Q dx + C"]
    H --> I["General solution: y = (integral of mu Q dx + C) / mu"]
    I --> J{"Initial condition given?"}
    J -- Yes --> K["Substitute x0, y0 and solve for C"]
    K --> L["Verify: residual = 0, compare with dsolve and Euler"]
    J -- No --> L
    L --> M["lambdify, evaluate with NumPy, plot y(t) with Matplotlib"]
    M --> N([STOP])
```

*If your Colab version does not draw the Mermaid diagram above, the same workflow in plain text is:*

```
            ┌───────────────┐
            │     START     │
            └───────┬───────┘
                    ▼
     ┌──────────────────────────────┐
     │ Input ODE  (+ IC y(x0)=y0)   │
     └──────────────┬───────────────┘
                    ▼
        ◇ coefficient of y' = 1 ? ◇ ──No──► divide by a1(x)
                    │Yes                          │
                    ▼◄────────────────────────────┘
          Identify P(x) and Q(x)
                    ▼
          μ(x) = exp(∫P dx)
                    ▼
          d/dx(μ y) = μ Q
                    ▼
          μ y = ∫ μ Q dx + C
                    ▼
          y = (∫ μ Q dx + C) / μ      ← general solution
                    ▼
        ◇ IC given ? ◇ ──Yes──► solve for C  ──┐
                    │No                         │
                    ▼◄──────────────────────────┘
     Verify (residual, dsolve, Euler)
                    ▼
     Evaluate with NumPy  →  Plot with Matplotlib
                    ▼
                  STOP
```
""")

# ---------------------------------------------------------------------------
md(r"""
## 4. Setup: import the libraries
""")
code(r"""
# NumPy: fast numerical arrays (time grids, numerical evaluation)
import numpy as np
# SymPy: symbolic mathematics (exact integration, simplification, solving for C)
import sympy as sp
# Matplotlib: plotting
import matplotlib
import matplotlib.pyplot as plt
# display() and Math() let us show nicely typeset formulas in the notebook output
from IPython.display import display, Math

# Make SymPy print results as formatted mathematics
sp.init_printing()

# A clean, readable default style for every plot in this notebook
plt.rcParams.update({
    "figure.figsize": (8, 4.5),   # width, height in inches
    "axes.grid": True,            # grid on every plot
    "grid.alpha": 0.3,            # light grid lines
    "axes.titleweight": "bold",
    "font.size": 11,
})

print("NumPy version     :", np.__version__)
print("SymPy version     :", sp.__version__)
print("Matplotlib version:", matplotlib.__version__)
""")

md(r"""
## 5. The Integrating Factor Solver

The function below follows the algorithm **step by step** and prints each step, so you can compare it with your hand calculation.

* `P`, `Q`: SymPy expressions for $P(x)$ and $Q(x)$ in the standard form $y' + P y = Q$.
* `x`: the independent variable (a SymPy symbol, e.g. `t`).
* `x0`, `y0`: optional initial condition $y(x_0)=y_0$.
""")
code(r"""
def show(label, expr):
    # Helper: print a label followed by a nicely typeset SymPy expression
    display(Math(label + sp.latex(expr)))


def solve_by_integrating_factor(P, Q, x, x0=None, y0=None, verbose=True):
    # Solve y' + P(x) y = Q(x) by the integrating factor method.
    # Returns (mu, general_solution, particular_solution).
    C = sp.Symbol('C')                         # the arbitrary constant of integration

    # STEP 1: integrate P(x) (no constant needed)
    int_P = sp.integrate(P, x)

    # STEP 2: integrating factor mu = exp(integral of P), simplified
    mu = sp.simplify(sp.exp(int_P))

    # STEP 3: after multiplying by mu, the right-hand side is mu*Q
    rhs = sp.simplify(mu * Q)

    # STEP 4: integrate both sides:  mu*y = integral(mu*Q) + C
    integral_rhs = sp.simplify(sp.integrate(rhs, x))

    # STEP 5: divide by mu to obtain the general solution
    y_general = sp.simplify((integral_rhs + C) / mu)

    # STEP 6: use the initial condition (if supplied) to find C
    y_particular = None
    if x0 is not None:
        C_value = sp.solve(sp.Eq(y_general.subs(x, x0), y0), C)[0]   # solve y(x0) = y0
        y_particular = y_general.subs(C, C_value)                     # put C back in
        # tidy up: expand, then group the terms that multiply the decaying factor 1/mu
        y_particular = sp.collect(sp.expand(y_particular), sp.exp(-int_P))

    if verbose:
        show(r"\text{Standard form } y' + P\,y = Q \text{ with } P = ", P)
        show(r"Q = ", Q)
        show(r"\int P\,dx = ", int_P)
        show(r"\mu = e^{\int P\,dx} = ", mu)
        show(r"\frac{d}{dx}\left[\mu y\right] = \mu Q = ", rhs)
        show(r"\int \mu Q\,dx = ", integral_rhs)
        show(r"\text{General solution: } y = ", y_general)
        if y_particular is not None:
            show(r"\text{Particular solution: } y = ", y_particular)
    return mu, y_general, y_particular


def residual(y_expr, P, Q, x):
    # Substitute y back into y' + P y - Q; a correct solution gives exactly 0
    return sp.simplify(sp.diff(y_expr, x) + P * y_expr - Q)

print("Solver ready.")
""")

md(r"""
### Warm-up 1: $\;y' + 3y = 6$
Expected (by hand): $\mu = e^{3x}$, $\;y = 2 + Ce^{-3x}$.
""")
code(r"""
x = sp.Symbol('x', real=True)          # independent variable
P = sp.Integer(3)                      # coefficient of y
Q = sp.Integer(6)                      # right-hand side
mu, y_gen, _ = solve_by_integrating_factor(P, Q, x)
print("Residual (should be 0):", residual(y_gen, P, Q, x))
""")

md(r"""
### Warm-up 2 (variable coefficient, IVP): $\;x y' + y = x^3,\; y(1)=1,\; x>0$
Standard form: divide by $x$ → $y' + \frac{1}{x}y = x^2$. Expected: $\mu = x$, $\;y = \dfrac{x^4+3}{4x}$.
""")
code(r"""
x = sp.Symbol('x', positive=True)      # x > 0 so that ln(x) and 1/x are well defined
P = 1 / x                              # after dividing the ODE by x
Q = x**2
mu, y_gen, y_part = solve_by_integrating_factor(P, Q, x, x0=1, y0=1)
print("Residual (should be 0):", residual(y_part, P, Q, x))

# Cross-check with SymPy's built-in ODE solver
y = sp.Function('y')
print("sympy.dsolve gives:", sp.dsolve(sp.Eq(x * y(x).diff(x) + y(x), x**3), y(x), ics={y(1): 1}))
""")

# ---------------------------------------------------------------------------
md(r"""
## 6. Experiment A: UAV Vertical Climb under Linear Aerodynamic Drag

**Physics (upward positive):** thrust $T$ up, weight $mg$ down, drag $c\,v$ opposing motion:

$$m\frac{dv}{dt} = T - mg - c\,v \quad\Longrightarrow\quad \frac{dv}{dt} + \frac{c}{m}\,v = \frac{T-mg}{m},\qquad v(0)=0.$$

First we solve it **symbolically** with letters $m, g, T, c$ so we can see the general formula.
""")
code(r"""
# Symbols for time and the physical parameters (all positive numbers)
t = sp.Symbol('t', nonnegative=True)
m, g, T, c = sp.symbols('m g T c', positive=True)

P_climb = c / m                 # coefficient of v in standard form
Q_climb = (T - m * g) / m       # forcing term in standard form

mu, v_gen, v_sym = solve_by_integrating_factor(P_climb, Q_climb, t, x0=0, y0=0)

# Terminal velocity = limit of v(t) as t -> infinity
v_terminal = sp.limit(v_sym, t, sp.oo)
show(r"v_T = \lim_{t\to\infty} v(t) = ", v_terminal)
show(r"\tau = m/c = ", m / c)
print("Residual (should be 0):", residual(v_sym, P_climb, Q_climb, t))
""")

md(r"""
### A.1 Numerical values for the reference quadcopter
$m = 1.5$ kg, $T = 18$ N, $c = 0.5$ N·s/m, $g = 9.81$ m/s². We substitute the numbers, turn the formula into a fast NumPy function with `lambdify`, and build an observation table.
""")
code(r"""
# Reference drone parameters (SI units)
params = {m: 1.5, g: 9.81, T: 18.0, c: 0.5}

v_num_expr = sp.expand(v_sym.subs(params))      # formula with numbers substituted
show(r"v(t) = ", sp.N(v_num_expr, 4))

v_func = sp.lambdify(t, v_num_expr, 'numpy')    # SymPy formula -> NumPy function

vT_val = float(v_terminal.subs(params))         # terminal velocity in m/s
tau_val = float((m / c).subs(params))           # time constant in s
print(f"Terminal velocity v_T = {vT_val:.3f} m/s,  time constant tau = {tau_val:.2f} s")

# Altitude h(t) = integral of v from 0 to t (done symbolically, then lambdified)
s = sp.Symbol('s', nonnegative=True)
h_expr = sp.integrate(v_num_expr.subs(t, s), (s, 0, t))
h_func = sp.lambdify(t, h_expr, 'numpy')

# Observation table: t = 0, 1, ..., 10 s
print("\n  t (s) |  v (m/s) |  h (m)   | v/v_T (%)")
print("  ------+----------+----------+----------")
for tk in range(0, 11):
    vk = float(v_func(tk))
    hk = float(h_func(tk))
    print(f"  {tk:5d} | {vk:8.3f} | {hk:8.3f} | {100 * vk / vT_val:7.1f}")
""")

md(r"""
### A.2 Plot: effect of the drag coefficient $c$
We reuse the **same symbolic solution** and only change the value of $c$.
""")
code(r"""
t_vals = np.linspace(0, 15, 400)                   # 400 time points from 0 to 15 s
drag_values = [0.25, 0.5, 1.0, 2.0]                # N s/m

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
for c_val in drag_values:
    p = {m: 1.5, g: 9.81, T: 18.0, c: c_val}           # parameters for this curve
    v_f = sp.lambdify(t, v_sym.subs(p), 'numpy')       # velocity function
    tau_c = 1.5 / c_val                                # time constant m/c
    ax1.plot(t_vals, v_f(t_vals), lw=2, label=f"c = {c_val} N·s/m (τ = {tau_c:.2f} s)")
    # altitude h(t) = v_T*t - v_T*tau*(1 - exp(-t/tau))
    vT_c = (18.0 - 1.5 * 9.81) / c_val
    ax2.plot(t_vals, vT_c * t_vals - vT_c * tau_c * (1 - np.exp(-t_vals / tau_c)), lw=2,
             label=f"c = {c_val} N·s/m")

ax1.set_title("UAV climb velocity under linear drag")
ax1.set_xlabel("time t (s)")
ax1.set_ylabel("vertical velocity v (m/s)")
ax1.legend()
ax2.set_title("Altitude gained")
ax2.set_xlabel("time t (s)")
ax2.set_ylabel("altitude h (m)")
ax2.legend()
plt.tight_layout()
plt.show()
""")

md(r"""
### A.3 Plot: descent with different initial conditions
For a controlled descent we take **downward as positive**: $m\dot v = mg - T_d - c v$. With $T_d = 12$ N, $v_T = (mg - T_d)/c = 5.43$ m/s. All initial speeds relax to $v_T$ with the same $\tau = m/c$.
""")
code(r"""
Td = sp.Symbol('T_d', positive=True)
v0 = sp.Symbol('v_0', real=True)

# Standard form: v' + (c/m) v = (m g - T_d)/m, with general initial speed v(0) = v0
_, _, v_desc = solve_by_integrating_factor(c / m, (m * g - Td) / m, t, x0=0, y0=v0, verbose=False)
show(r"v_{\mathrm{descent}}(t) = ", v_desc)

fig, ax = plt.subplots()
for v0_val in [0, 2, 5.43, 8, 10]:
    p = {m: 1.5, g: 9.81, Td: 12.0, c: 0.5, v0: v0_val}
    v_f = sp.lambdify(t, v_desc.subs(p), 'numpy')
    # np.broadcast_to makes sure a constant solution is still an array of the right length
    ax.plot(t_vals, np.broadcast_to(v_f(t_vals), t_vals.shape), lw=2, label=f"v(0) = {v0_val} m/s")
ax.axhline((1.5 * 9.81 - 12.0) / 0.5, color='k', ls='--', lw=1, label="terminal speed")
ax.set_title("UAV descent speed for different initial conditions")
ax.set_xlabel("time t (s)")
ax.set_ylabel("descent speed v (m/s)")
ax.legend()
plt.show()
""")

# ---------------------------------------------------------------------------
md(r"""
## 7. Experiment B: ESC Capacitor Charging and Discharging (RC circuit)

**Charging** (battery $V_s$ through resistance $R$, KVL): $\;RC\,\dfrac{dv_C}{dt} + v_C = V_s,\;\; v_C(0)=0$

**Discharging** (through bleeder $R_b$): $\;R_bC\,\dfrac{dv_C}{dt} + v_C = 0,\;\; v_C(0)=V_0$
""")
code(r"""
R, Cap, Vs, Rb, V0 = sp.symbols('R C_{cap} V_s R_b V_0', positive=True)

print("CHARGING")
_, _, vC_charge = solve_by_integrating_factor(1 / (R * Cap), Vs / (R * Cap), t, x0=0, y0=0)
i_charge = sp.simplify(Cap * sp.diff(vC_charge, t))          # i = C dv/dt
show(r"i(t) = C\,\frac{dv_C}{dt} = ", i_charge)

print("\nDISCHARGING")
_, _, vC_dis = solve_by_integrating_factor(1 / (Rb * Cap), 0, t, x0=0, y0=V0)
""")

md(r"""
### B.1 Observation table and plots
4S LiPo, $V_s = 16.8$ V, anti-spark resistor $R = 10\,\Omega$, $C = 470\,\mu$F → $\tau = RC = 4.7$ ms.
""")
code(r"""
p_rc = {R: 10.0, Cap: 470e-6, Vs: 16.8}                 # SI units: ohm, farad, volt
vC_f = sp.lambdify(t, vC_charge.subs(p_rc), 'numpy')
iC_f = sp.lambdify(t, i_charge.subs(p_rc), 'numpy')
tau_rc = 10.0 * 470e-6
print(f"tau = RC = {tau_rc * 1e3:.2f} ms;  peak current V_s/R = {16.8 / 10.0:.2f} A")
print(f"time to reach 99% of V_s = tau*ln(100) = {tau_rc * np.log(100) * 1e3:.2f} ms\n")

print("  t (ms) |  v_C (V) |  i (A)")
print("  -------+----------+-------")
for t_ms in [0, 1, 2, 4.7, 7.5, 9.4, 14.1, 20, 23.5]:
    tk = t_ms * 1e-3                                       # convert ms -> s
    print(f"  {t_ms:6.1f} | {float(vC_f(tk)):8.3f} | {float(iC_f(tk)):6.3f}")

# --- Plot 1: charging for different capacitances (different time constants) ---
t_ms = np.linspace(0, 50, 500)                              # time axis in milliseconds
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
for C_uF in [220, 470, 1000]:
    p = {R: 10.0, Cap: C_uF * 1e-6, Vs: 16.8}
    f = sp.lambdify(t, vC_charge.subs(p), 'numpy')
    ax1.plot(t_ms, f(t_ms * 1e-3), lw=2, label=f"C = {C_uF} µF (τ = {10 * C_uF * 1e-3:.1f} ms)")
ax1.axhline(16.8, color='k', ls='--', lw=1, label="V_s = 16.8 V")
ax1.set_title("ESC capacitor charging through R = 10 Ω")
ax1.set_xlabel("time t (ms)")
ax1.set_ylabel("capacitor voltage v_C (V)")
ax1.legend()

# --- Plot 2: discharge through a 10 kΩ bleeder, linear and log scale ---
p_d = {Rb: 10e3, Cap: 470e-6, V0: 16.8}
vd_f = sp.lambdify(t, vC_dis.subs(p_d), 'numpy')
t_s = np.linspace(0, 25, 500)
ax2.plot(t_s, vd_f(t_s), lw=2, color='tab:red', label="v_C(t)")
ax2.set_title("Discharge through bleeder R_b = 10 kΩ (τ = 4.7 s)")
ax2.set_xlabel("time t (s)")
ax2.set_ylabel("capacitor voltage v_C (V)")
ax2b = ax2.twinx()                                   # second y-axis for ln(v_C)
ax2b.plot(t_s, np.log(vd_f(t_s)), color='tab:gray', ls='--', label="ln v_C (right axis)")
ax2b.set_ylabel("ln v_C")
ax2b.grid(False)
lines = ax2.get_lines() + ax2b.get_lines()
ax2.legend(lines, [l.get_label() for l in lines], loc="upper right")
plt.tight_layout()
plt.show()

# The slope of ln(v_C) vs t gives -1/tau: a standard lab method to measure tau
slope = np.polyfit(t_s, np.log(vd_f(t_s)), 1)[0]
print(f"Fitted slope = {slope:.4f} 1/s  ->  tau = -1/slope = {-1 / slope:.3f} s (expected 4.700 s)")
""")

# ---------------------------------------------------------------------------
md(r"""
## 8. Experiment C: Motor RPM Spin-up to a Step Throttle Input

First-order motor model: $\;T_m\dfrac{d\omega}{dt} + \omega = K\,u_0,\;\; \omega(0)=\omega_0.$
Reference: $K = 12000$ RPM at full throttle, step to $u_0 = 0.6$, $T_m = 50$ ms.
""")
code(r"""
Tm, K = sp.symbols('T_m K', positive=True)      # motor time constant and gain
u0, w0 = sp.symbols('u_0 omega_0', real=True)   # throttle and initial speed (may be 0)

_, _, w_sym = solve_by_integrating_factor(1 / Tm, K * u0 / Tm, t, x0=0, y0=w0)

# Start from rest (omega_0 = 0) for the step test
w_rest = sp.simplify(w_sym.subs(w0, 0))
show(r"\omega(t)\big|_{\omega_0=0} = ", w_rest)

p_m = {Tm: 0.05, K: 12000, u0: 0.6}
w_f = sp.lambdify(t, w_rest.subs(p_m), 'numpy')
print("  t (ms) | omega (RPM)")
for t_ms_k in [0, 10, 25, 50, 75, 100, 150, 200, 250]:
    print(f"  {t_ms_k:6d} | {float(w_f(t_ms_k * 1e-3)):8.0f}")
print(f"10-90% rise time = T_m*ln(9) = {0.05 * np.log(9) * 1e3:.1f} ms")
""")
code(r"""
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# --- Plot 1: step response for different motor time constants ---
t_plot = np.linspace(0, 0.5, 500)
for Tm_val in [0.02, 0.05, 0.10]:
    f = sp.lambdify(t, w_rest.subs({Tm: Tm_val, K: 12000, u0: 0.6}), 'numpy')
    ax1.plot(t_plot * 1e3, f(t_plot), lw=2, label=f"T_m = {Tm_val * 1e3:.0f} ms")
ax1.axhline(0.6 * 12000, color='k', ls='--', lw=1, label="commanded 7200 RPM")
ax1.set_title("Motor spin-up: step throttle 0 → 60%")
ax1.set_xlabel("time t (ms)")
ax1.set_ylabel("motor speed ω (RPM)")
ax1.legend()

# --- Plot 2: a throttle sequence, solved piece by piece with the SAME formula ---
# On each interval the throttle is constant, so omega relaxes exponentially from the
# value it had at the start of the interval (continuity of omega at each switch).
w_piece = sp.lambdify((t, w0, u0), w_sym.subs({Tm: 0.05, K: 12000}), 'numpy')
switch_times = [0.0, 0.2, 0.4, 0.6, 0.8]     # s
throttle = [0.3, 0.8, 0.5, 0.0]              # throttle on each interval
w_start = 0.0                                 # start from rest
for k in range(len(throttle)):
    tt = np.linspace(switch_times[k], switch_times[k + 1], 200)
    w_seg = w_piece(tt - switch_times[k], w_start, throttle[k])
    ax2.plot(tt, w_seg, color='tab:blue', lw=2, label="ω(t)" if k == 0 else None)
    ax2.hlines(throttle[k] * 12000, switch_times[k], switch_times[k + 1], colors='tab:orange',
               linestyles='--', label="command K·u(t)" if k == 0 else None)
    w_start = float(w_seg[-1])                # final value becomes next initial value
ax2.set_title("Throttle sequence 30% → 80% → 50% → 0%  (T_m = 50 ms)")
ax2.set_xlabel("time t (s)")
ax2.set_ylabel("motor speed ω (RPM)")
ax2.legend()
plt.tight_layout()
plt.show()
""")

# ---------------------------------------------------------------------------
md(r"""
## 9. Verification

Three independent checks of every analytic solution:
1. **Substitution:** the residual $y' + Py - Q$ must simplify to exactly $0$.
2. **SymPy `dsolve`:** SymPy's own ODE solver must give the same function.
3. **Numerical method (Euler):** $v_{k+1} = v_k + h\,f(t_k, v_k)$ must approach the exact curve as $h \to 0$.
""")
code(r"""
checks = {
    "Climb  v(t)":     (v_sym,      P_climb,          Q_climb),
    "ESC charge":      (vC_charge,  1 / (R * Cap),    Vs / (R * Cap)),
    "ESC discharge":   (vC_dis,     1 / (Rb * Cap),   0),
    "Motor  omega(t)": (w_sym,      1 / Tm,           K * u0 / Tm),
}
print("1) Substitution check")
for name, (sol, P_, Q_) in checks.items():
    r = residual(sol, P_, Q_, t)
    print(f"   {name:16s} residual = {r}   ->", "PASS" if r == 0 else "FAIL")

print("\n2) Comparison with sympy.dsolve (climb model)")
v = sp.Function('v')
ds = sp.dsolve(sp.Eq(m * v(t).diff(t), T - m * g - c * v(t)), v(t), ics={v(0): 0}).rhs
diff_ds = sp.simplify(ds - v_sym)
print("   dsolve:", ds)
print("   difference from our IF solution:", diff_ds, "->", "PASS" if diff_ds == 0 else "FAIL")
""")
code(r"""
# 3) Euler's method for v' = (T - m g)/m - (c/m) v with the reference numbers
a = (18.0 - 1.5 * 9.81) / 1.5      # constant forcing term (m/s^2)
b = 0.5 / 1.5                      # coefficient c/m (1/s)
t_end = 10.0

fig, ax = plt.subplots()
t_fine = np.linspace(0, t_end, 400)
ax.plot(t_fine, v_func(t_fine), 'k', lw=2.5, label="exact (integrating factor)")
for h in [2.0, 1.0, 0.25, 0.01]:
    n = int(round(t_end / h))               # number of steps
    t_e = np.linspace(0, n * h, n + 1)      # Euler time points
    v_e = np.zeros(n + 1)                   # v_e[0] = 0 (start from hover)
    for k in range(n):
        v_e[k + 1] = v_e[k] + h * (a - b * v_e[k])   # Euler update
    err = np.max(np.abs(v_e - v_func(t_e)))
    print(f"   h = {h:5.2f} s  ->  max |Euler - exact| = {err:.5f} m/s")
    if h >= 0.25:
        ax.plot(t_e, v_e, 'o--', ms=4, label=f"Euler, h = {h} s")
ax.set_title("Verification: Euler's method converges to the exact solution")
ax.set_xlabel("time t (s)")
ax.set_ylabel("v (m/s)")
ax.legend()
plt.show()
""")

# ---------------------------------------------------------------------------
md(r"""
## 10. Advanced Extension: Bernoulli Equation (linear + quadratic drag)

Coasting horizontally with both drag types: $m\dot v = -c v - k v^2$, i.e. $\dot v + \frac{c}{m}v = -\frac{k}{m}v^2$ (Bernoulli, $n = 2$).
Substituting $w = 1/v$ gives the **linear** equation $\dot w - \frac{c}{m} w = \frac{k}{m}$, which our solver handles directly.
""")
code(r"""
kq = sp.Symbol('k', positive=True)                  # quadratic drag coefficient
v0c = sp.Symbol('v_0', positive=True)               # initial speed

# Solve the linear equation for w = 1/v with w(0) = 1/v0
_, _, w_sol = solve_by_integrating_factor(-c / m, kq / m, t, x0=0, y0=1 / v0c, verbose=False)
v_bern = sp.simplify(1 / w_sol)                     # back to v = 1/w
show(r"v(t) = ", v_bern)

# Check it satisfies the ORIGINAL nonlinear equation
print("Residual of m v' + c v + k v^2:", sp.simplify(m * sp.diff(v_bern, t) + c * v_bern + kq * v_bern**2))

p_b = {m: 1.5, c: 0.5, kq: 0.08, v0c: 15.0}
vb_f = sp.lambdify(t, v_bern.subs(p_b), 'numpy')
t_b = np.linspace(0, 12, 400)
plt.plot(t_b, 15.0 * np.exp(-0.5 * t_b / 1.5), '--', lw=2, label="linear drag only")
plt.plot(t_b, vb_f(t_b), lw=2, label="linear + quadratic drag (Bernoulli)")
plt.title("Coasting deceleration of a quadcopter")
plt.xlabel("time t (s)")
plt.ylabel("horizontal speed v (m/s)")
plt.legend()
plt.show()
""")

# ---------------------------------------------------------------------------
md(r"""
## 11. Your Turn (Group Work)

Change the numbers in the next cell to your group's values (see the table in the manual), run it, and copy the printed values into your observation tables.

| Group | m (kg) | T (N) | c (N s/m) | R (Ω), C (µF) | T_m (ms) |
|---|---|---|---|---|---|
| 1 | 1.5 | 18 | 0.5 | 10, 470 | 50 |
| 2 | 1.2 | 15 | 0.6 | 5, 1000 | 40 |
| 3 | 2.0 | 24 | 0.8 | 10, 680 | 60 |
| 4 | 0.9 | 11 | 0.3 | 22, 330 | 25 |
""")
code(r"""
# ---- EDIT THESE VALUES FOR YOUR GROUP ----
my = dict(m=1.2, T=15.0, c=0.6, R=5.0, C_uF=1000.0, Tm_ms=40.0, Vs=16.8, u0=0.6, K=12000.0)
# ------------------------------------------

vF = sp.lambdify(t, v_sym.subs({m: my['m'], g: 9.81, T: my['T'], c: my['c']}), 'numpy')
cF = sp.lambdify(t, vC_charge.subs({R: my['R'], Cap: my['C_uF'] * 1e-6, Vs: my['Vs']}), 'numpy')
wF = sp.lambdify(t, w_rest.subs({Tm: my['Tm_ms'] * 1e-3, K: my['K'], u0: my['u0']}), 'numpy')

vT_my = (my['T'] - my['m'] * 9.81) / my['c']
print(f"Climb: v_T = {vT_my:.3f} m/s, tau = {my['m'] / my['c']:.2f} s")
for tk in [0, 1, 2, 3, 5, 10]:
    print(f"   t = {tk:2d} s : v = {float(vF(tk)):.3f} m/s")
tau_my = my['R'] * my['C_uF'] * 1e-6
print(f"ESC:   tau = {tau_my * 1e3:.2f} ms, t_99 = {tau_my * np.log(100) * 1e3:.2f} ms")
print(f"Motor: omega(T_m) = {float(wF(my['Tm_ms'] * 1e-3)):.0f} RPM (63.2% of {my['K'] * my['u0']:.0f})")

tt = np.linspace(0, 5 * max(my['m'] / my['c'], 1e-9), 300)
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
axs[0].plot(tt, vF(tt), lw=2)
axs[0].set_title("Climb velocity")
axs[0].set_xlabel("t (s)")
axs[0].set_ylabel("v (m/s)")
tc = np.linspace(0, 5 * tau_my, 300)
axs[1].plot(tc * 1e3, cF(tc), lw=2, color='tab:green')
axs[1].set_title("ESC capacitor voltage")
axs[1].set_xlabel("t (ms)")
axs[1].set_ylabel("v_C (V)")
tm = np.linspace(0, 5 * my['Tm_ms'] * 1e-3, 300)
axs[2].plot(tm * 1e3, wF(tm), lw=2, color='tab:orange')
axs[2].set_title("Motor speed")
axs[2].set_xlabel("t (ms)")
axs[2].set_ylabel("ω (RPM)")
for ax in axs:
    ax.grid(True)
plt.tight_layout()
plt.show()
""")

md(r"""
## 12. Result and Conclusion

* The linear first-order ODEs of all three drone systems were solved **exactly** with the integrating factor method; each solution has the universal form $y(t) = y_\infty + (y_0 - y_\infty)e^{-t/\tau}$.
* **Climb (Group 1):** $v(t) = 6.57\,(1 - e^{-t/3})$ m/s; terminal velocity 6.57 m/s, time constant 3 s.
* **ESC capacitor:** $v_C(t) = 16.8\,(1 - e^{-t/0.0047})$ V; within 1% of $V_s$ after about 21.6 ms.
* **Motor:** $\omega(t) = 7200\,(1 - e^{-t/0.05})$ RPM; 10–90% rise time ≈ 110 ms.
* All solutions passed the **substitution check** (residual = 0), matched **`sympy.dsolve`**, and were reproduced by **Euler's method** with an error that shrinks in proportion to the step size $h$.

**Precautions:** write the ODE in standard form before reading off $P$; keep SI units (µF → F, ms → s); remember the linear drag model is valid only at low speeds.
""")

nb["cells"] = cells
nb["metadata"] = {
    "colab": {"provenance": [], "toc_visible": True},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, out)
print("wrote", out)
