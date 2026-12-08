"""Shared solvers and models for Practical 6 (1D heat equation, finite differences).

All material and drone parameters are ILLUSTRATIVE example values representative of a small
quadcopter (200 mm aluminium / carbon-fibre motor arm, aluminium battery heatsink strip);
they are not measurements of any particular aircraft or product.
"""
import numpy as np

# ------------------------------------------------------------------ materials (illustrative)
#            k [W/(m K)]   rho [kg/m^3]   c [J/(kg K)]
MATERIALS = {
    "Aluminium 6061-T6": dict(k=167.0, rho=2700.0, c=896.0),
    "Carbon-fibre laminate (axial)": dict(k=7.0, rho=1600.0, c=800.0),
    "Copper": dict(k=401.0, rho=8933.0, c=385.0),
    "Stainless steel 304": dict(k=14.9, rho=7900.0, c=477.0),
    "Glass-fibre (G10)": dict(k=0.29, rho=1800.0, c=1000.0),
}


def diffusivity(k, rho, c, **_):
    """Thermal diffusivity alpha = k / (rho c)   [m^2/s]."""
    return k / (rho * c)


ALPHA_AL = diffusivity(**MATERIALS["Aluminium 6061-T6"])            # 6.90e-5 m^2/s
ALPHA_CF = diffusivity(**MATERIALS["Carbon-fibre laminate (axial)"])  # 5.47e-6 m^2/s

# ------------------------------------------------------------------ motor arm (Application 1)
ARM = dict(L=0.20, T_motor=85.0, T_hub=25.0, T0=25.0, alpha=ALPHA_AL)

# ------------------------------------------------------------------ heatsink strip (Application 2)
# 120 mm x 20 mm x 2 mm aluminium strip, root bonded to a cell at 55 C, tip free (insulated),
# convective loss h = 25 W/(m^2 K) to 25 C air (prop-wash forced convection, illustrative).
SINK = dict(L=0.12, w=0.020, t=0.002, h=25.0, T_base=55.0, T_air=25.0, T0=25.0,
            **MATERIALS["Aluminium 6061-T6"])


def fin_beta(h, w, t, k, rho, c, **_):
    """Lateral convective loss coefficient beta = h P / (rho c A_c)  [1/s]  and m^2 = hP/(k A_c)."""
    P, Ac = 2 * (w + t), w * t
    return h * P / (rho * c * Ac), h * P / (k * Ac)


# ------------------------------------------------------------------ the solvers
def ftcs(u0, r, nsteps, left=("D", None), right=("D", None), beta_dt=0.0, u_inf=0.0, store_every=1):
    """Explicit FTCS:  u_i^{n+1} = u_i + r (u_{i+1} - 2u_i + u_{i-1}) - beta_dt (u_i - u_inf).

    left/right = ("D", value) Dirichlet (value None -> keep initial end value)
               = ("N", flux_grad) Neumann du/dx = g, imposed with a ghost node
                 (g = 0: insulated).  dx is folded in through `gdx` = g*dx.
    Returns array of stored time levels, shape (nstored, N).
    """
    u = np.array(u0, float).copy()
    out = [u.copy()]
    for n in range(1, nsteps + 1):
        un = u.copy()
        u[1:-1] = un[1:-1] + r * (un[2:] - 2 * un[1:-1] + un[:-2]) - beta_dt * (un[1:-1] - u_inf)
        # left boundary
        if left[0] == "D":
            u[0] = un[0] if left[1] is None else left[1]
        else:  # ghost u_{-1} = u_1 - 2 g dx  (central difference of du/dx = g)
            ghost = un[1] - 2 * left[1]
            u[0] = un[0] + r * (un[1] - 2 * un[0] + ghost) - beta_dt * (un[0] - u_inf)
        if right[0] == "D":
            u[-1] = un[-1] if right[1] is None else right[1]
        else:  # ghost u_{N} = u_{N-2} + 2 g dx
            ghost = un[-2] + 2 * right[1]
            u[-1] = un[-1] + r * (ghost - 2 * un[-1] + un[-2]) - beta_dt * (un[-1] - u_inf)
        if n % store_every == 0:
            out.append(u.copy())
    return np.array(out)


def thomas(a, b, c, d):
    """Solve a tridiagonal system: a = sub-diagonal (len n, a[0] unused), b = diag, c = super (c[-1] unused)."""
    n = len(b)
    cp, dp = np.zeros(n), np.zeros(n)
    cp[0], dp[0] = c[0] / b[0], d[0] / b[0]
    for i in range(1, n):
        m = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / m if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / m
    x = np.zeros(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def theta_scheme(u0, r, nsteps, theta, uL, uR, store_every=1):
    """theta-method with Dirichlet ends: theta = 0 FTCS, 1 BTCS, 0.5 Crank-Nicolson."""
    u = np.array(u0, float).copy()
    u[0], u[-1] = uL, uR
    M = len(u) - 2
    a = np.full(M, -theta * r); b = np.full(M, 1 + 2 * theta * r); c = np.full(M, -theta * r)
    out = [u.copy()]
    for n in range(1, nsteps + 1):
        rhs = u[1:-1] + (1 - theta) * r * (u[2:] - 2 * u[1:-1] + u[:-2])
        rhs[0] += theta * r * uL
        rhs[-1] += theta * r * uR
        u[1:-1] = thomas(a, b, c, rhs)
        if n % store_every == 0:
            out.append(u.copy())
    return np.array(out)


def arm_exact(x, t, L=0.20, T_motor=85.0, T_hub=25.0, alpha=ALPHA_AL, nterms=400, **_):
    """Exact series for u(0,t)=T_motor, u(L,t)=T_hub, u(x,0)=T_hub (uniform start at ambient)."""
    x = np.asarray(x, float)
    dT = T_motor - T_hub
    u = T_motor - dT * x / L
    for n in range(1, nterms + 1):
        u = u - (2 * dT / (n * np.pi)) * np.exp(-alpha * (n * np.pi / L) ** 2 * t) * np.sin(n * np.pi * x / L)
    return u


def amplification(theta_k, r, theta=0.0):
    """von Neumann amplification factor of the theta-method for wavenumber angle theta_k = k dx."""
    s = 4 * r * np.sin(theta_k / 2) ** 2
    return (1 - (1 - theta) * s) / (1 + theta * s)


# ------------------------------------------------------------------ arm with convective loss (prop-wash)
# square aluminium tube 16 mm outside, 1 mm wall; h = 40 W/(m^2 K) forced convection (illustrative)
ARM_TUBE = dict(a_out=0.016, wall=0.001, h=40.0)


def tube_fin(a_out, wall, h, k=167.0, rho=2700.0, c=896.0, **_):
    Ac = a_out ** 2 - (a_out - 2 * wall) ** 2
    P = 4 * a_out
    return h * P / (rho * c * Ac), h * P / (k * Ac), Ac, P


def arm_grid(N=41, r=0.4, L=0.20, alpha=ALPHA_AL):
    x = np.linspace(0, L, N); dx = x[1] - x[0]; dt = r * dx ** 2 / alpha
    return x, dx, dt


def simulate_arm(t_end=600.0, N=41, r=0.4, store_dt=1.0, **kw):
    """FTCS for the motor arm: u(0)=85, u(L)=25, u(x,0)=25. Returns x, t_stored, U."""
    p = dict(ARM); p.update(kw)
    x, dx, dt = arm_grid(N, r, p["L"], p["alpha"])
    nsteps = int(round(t_end / dt))
    every = max(1, int(round(store_dt / dt)))
    u0 = np.full(N, p["T0"]); u0[0] = p["T_motor"]; u0[-1] = p["T_hub"]
    U = ftcs(u0, r, nsteps, left=("D", p["T_motor"]), right=("D", p["T_hub"]), store_every=every)
    t = np.arange(U.shape[0]) * every * dt
    return x, t, U, dt
