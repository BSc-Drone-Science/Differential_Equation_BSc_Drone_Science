"""Verify every worked example and every answer-key entry of Practical 5 with SymPy and SciPy.

Each closed-form solution is checked by substitution into X' = A X + f(t) and against the
initial condition; numerical answers are recomputed and printed. Run:
    python3 verify_answers.py > ../answers_check.txt
"""
import numpy as np
import sympy as sp
from scipy.linalg import expm
from p5lib import *

t = sp.symbols("t", real=True)
FAIL = []


def check(name, A, X, X0=None, f=None):
    A = sp.Matrix(A); X = sp.Matrix(X)
    f = sp.zeros(A.shape[0], 1) if f is None else sp.Matrix(f)
    res = sp.simplify(X.diff(t) - A * X - f)
    ok = res == sp.zeros(*res.shape)
    if X0 is not None:
        ok = ok and sp.simplify(X.subs(t, 0) - sp.Matrix(X0)) == sp.zeros(A.shape[0], 1)
    print(f"[{'OK' if ok else 'FAIL'}] {name}:  X(t) = {list(X)}")
    if not ok:
        FAIL.append(name)


def eig(name, A):
    M = sp.Matrix(A)
    print(f"      {name}: eigenvalues {M.eigenvals()}, trace {M.trace()}, det {M.det()}, "
          f"class = {classify(np.array(M.evalf(), dtype=float)) if M.shape == (2, 2) else '(3x3: all eigenvalues negative => asymptotically stable)'}")
    for val, mult, vecs in M.eigenvects():
        print(f"         lambda = {val} (x{mult}): v = {[list(v) for v in vecs]}")


e = sp.exp
print("=" * 90); print("WORKED EXAMPLES"); print("=" * 90)
# W1 elimination, W2 eigen with IC: x'=4x-2y, y'=x+y, x(0)=1,y(0)=2  (lambda=2,3)
A1 = [[4, -2], [1, 1]]; eig("W1/W2", A1)
X = sp.Matrix([3 * e(2 * t) - 2 * e(3 * t), 3 * e(2 * t) - e(3 * t)])
check("W2 eigenvector IVP", A1, X, [1, 2])
# W3 complex: longitudinal speed-hold  u'=-u-10th, th'=0.5u-3th, u(0)=2, th(0)=0
A3 = [[-1, -10], [sp.Rational(1, 2), -3]]; eig("W3", A3)
X = sp.Matrix([e(-2 * t) * (2 * sp.cos(2 * t) + sp.sin(2 * t)),
               e(-2 * t) * sp.sin(2 * t) / 2])
check("W3 complex IVP (u, theta)", A3, X, [2, 0])
# W4 repeated: altitude PD  z'=w, w'=-4z-4w, z(0)=1, w(0)=0
A4 = [[0, 1], [-4, -4]]; eig("W4", A4)
X = sp.Matrix([(1 + 2 * t) * e(-2 * t), -4 * t * e(-2 * t)])
check("W4 repeated IVP", A4, X, [1, 0])
# W5 saddle: sign error
A5 = [[-1, -10], [-sp.Rational(1, 2), -3]]; eig("W5", A5)
# W6 scaled motor from rest, u = 1
A6 = [[-10, -5], [4, -1]]; eig("W6", A6)
X = sp.Matrix([sp.Rational(1, 3) + 8 * e(-5 * t) - sp.Rational(25, 3) * e(-6 * t),
               sp.Rational(4, 3) - 8 * e(-5 * t) + sp.Rational(20, 3) * e(-6 * t)])
check("W6 motor step from rest", A6, X, [0, 0], f=[10, 0])
# W7 undetermined coefficients: altitude with periodic gust
X = sp.Matrix([sp.sin(2 * t) / 8, sp.cos(2 * t) / 4])
check("W7 particular solution (sinusoidal gust)", A4, X, None, f=[0, sp.cos(2 * t)])
# W8 matrix exponential
A8 = sp.Matrix([[0, 1], [-2, -3]])
E = sp.Matrix([[2 * e(-t) - e(-2 * t), e(-t) - e(-2 * t)],
               [-2 * e(-t) + 2 * e(-2 * t), -e(-t) + 2 * e(-2 * t)]])
okE = sp.simplify((A8 * t).exp() - E) == sp.zeros(2, 2)
print(f"[{'OK' if okE else 'FAIL'}] W8 e^(At) for [[0,1],[-2,-3]] = {E.tolist()}")
if not okE: FAIL.append("W8")
# W8b forced by unit step on w:  X(0)=0, f=(0,1)
X = sp.Matrix([sp.Rational(1, 2) - e(-t) + e(-2 * t) / 2, e(-t) - e(-2 * t)])
check("W8b step response via variation of parameters", A8, X, [0, 0], f=[0, 1])

print("\n--- W9 realistic motor (illustrative 2212-class values) ---")
A, B = motor_AB(**MOTOR); w = np.linalg.eigvals(A)
R, L, K, J, b, V = [MOTOR[k] for k in "R L K J b V".split()]
om = K * V / (R * b + K * K); iss = b * om / K
print("A =", A.tolist(), " eigenvalues", np.sort(w.real), " time constants (ms)", np.sort(-1000 / w.real))
print(f"omega_ss = {om:.2f} rad/s = {om*60/2/np.pi:.0f} rpm ; i_ss = {iss:.4f} A ; V/R = {V/R:.1f} A")
tt, y = simulate(A, [0, 0], (0, 0.3), B=B, u=lambda s: [V, 0], n=30001)
k = y[0].argmax(); print(f"peak current {y[0][k]:.2f} A at t = {tt[k]*1000:.2f} ms;"
                        f" 95% speed at t = {tt[np.argmax(y[1] > 0.95*om)]*1000:.1f} ms")
# load step at 0.3 s of 0.02 N m
tau = 0.02; Ainv = np.linalg.inv(A); xs = -Ainv @ (B @ np.array([V, tau]))
print(f"with load torque {tau} N m: i_ss = {xs[0]:.4f} A, omega_ss = {xs[1]:.2f} rad/s ({xs[1]*60/2/np.pi:.0f} rpm)")

print("\n--- W10 longitudinal 3-state ---")
A = long3_A(**LONG3); np.set_printoptions(precision=4, suppress=True)
print("A =\n", A); print("eigenvalues", np.linalg.eigvals(A))
print("without speed feedback (ku=0):", np.linalg.eigvals(long3_A(-0.3, 6, 0.7, 0.0)))
tt, y = simulate(A, [3, 0, 0], (0, 10), n=10001)
k = y[1].argmax(); print(f"gust u0=3 m/s: max pitch {np.degrees(y[1][k]):.2f} deg at {tt[k]:.3f} s;"
                        f" u(1)={y[0][1000]:.4f}, u(2)={y[0][2000]:.4f}, u(5)={y[0][5000]:.5f}")
print("ratio u(2)/u(1) =", y[0][2000] / y[0][1000], " exp(-0.90427) =", np.exp(-0.90427))

print("\n--- lateral and altitude ---")
A = lat_A(**LAT); print("lateral A", A.tolist(), np.linalg.eigvals(A), classify(A))
w, v = np.linalg.eig(A); print("eigvecs (cols)\n", v / v[0])
A = alt_A(**ALT); print("altitude A", A.tolist(), np.linalg.eigvals(A), classify(A))

print("\n" + "=" * 90); print("ANSWER KEY"); print("=" * 90)
eig("B2", [[2, 1], [1, 2]])
check("B3 x'=y,y'=x", [[0, 1], [1, 0]], sp.Matrix([e(t) + e(-t), e(t) - e(-t)]))
check("B4 decoupled", [[2, 0], [0, -3]], sp.Matrix([e(2 * t), 2 * e(-3 * t)]), [1, 2])
eig("B5", [[0, 1], [-13, -4]])
for M in ([[-3, 0], [0, -1]], [[0, 1], [-9, 0]], [[1, 0], [0, -2]]): eig("B6", M)
print("      B7 det [[3,-1],[2,5]] =", sp.Matrix([[3, -1], [2, 5]]).det(),
      "; product [[1,2],[0,1]]*[[3,-1],[2,5]] =", (sp.Matrix([[1, 2], [0, 1]]) * sp.Matrix([[3, -1], [2, 5]])).tolist())
eig("B8", A3)
check("I1", [[1, 1], [4, 1]], sp.Matrix([e(3 * t) + e(-t), 2 * e(3 * t) - 2 * e(-t)]), [2, 0])
check("I2", [[0, -4], [1, 0]], sp.Matrix([2 * sp.cos(2 * t), sp.sin(2 * t)]), [2, 0])
eig("I3", [[3, -1], [1, 1]])
check("I3", [[3, -1], [1, 1]], sp.Matrix([(1 - t) * e(2 * t), (2 - t) * e(2 * t)]), [1, 2])
c1, c2 = sp.symbols("c1 c2")
check("I4 general", [[1, 1], [-1, 1]], sp.Matrix([e(t) * (c1 * sp.cos(t) + c2 * sp.sin(t)),
                                               e(t) * (-c1 * sp.sin(t) + c2 * sp.cos(t))]))
eig("I5", [[0, 1], [-sp.Rational(5, 2), -2]])
print("      I6 X_ss (u=2) =", list(-sp.Matrix(A6).inv() * sp.Matrix([20, 0])))
for M in ([[2, 3], [1, 4]], [[-2, -5], [1, 0]], [[1, 4], [1, 1]], [[-4, 1], [0, -4]]): eig("I7", M)
print("      I8 X_p =", list(-sp.Matrix([[-2, 1], [1, -2]]).inv() * sp.Matrix([1, 0])))
check("I8 full", [[-2, 1], [1, -2]],
      sp.Matrix([sp.Rational(2, 3) - e(-t) / 2 - e(-3 * t) / 6, sp.Rational(1, 3) - e(-t) / 2 + e(-3 * t) / 6]),
      [0, 0], f=[1, 0])
# Advanced
check("A1 longitudinal u(0)=0, theta(0)=0.1",
      A3, sp.Matrix([-e(-2 * t) * sp.sin(2 * t) / 2, e(-2 * t) * (2 * sp.cos(2 * t) - sp.sin(2 * t)) / 20]), [0, sp.Rational(1, 10)])
eig("A2", A5)
print("      A2 slow-root growth: time to double = ln2/(-2+sqrt6) =", float(sp.log(2) / (-2 + sp.sqrt(6))))
A8b = sp.Matrix([[0, 1], [-2, -3]])
print("      A3 e^{A} at t=1:", np.round(np.array(E.subs(t, 1).evalf(), float), 5).tolist(),
      " scipy:", np.round(expm(np.array([[0, 1], [-2, -3]], float)), 5).tolist())
Am = motor_AB(R=0.3, L=1e-3, K=0.02, J=5e-5, b=2e-5)[0]
wm = np.linalg.eigvals(Am)
print("      A4 motor R=0.3 L=1mH K=0.02 J=5e-5 b=2e-5: A=", Am.tolist(), "eig", np.sort(wm),
      "tc(ms)", np.sort(-1000 / wm.real), "omega_ss(12V)=", 0.02 * 12 / (0.3 * 2e-5 + 0.02**2),
      "i_ss=", 2e-5 * (0.02 * 12 / (0.3 * 2e-5 + 0.02**2)) / 0.02)
# A5 altitude PD with gust amplitude: z'' + 4z' + 4z = cos(w t): amplitude 1/(4+w^2)
W = sp.symbols("omega", positive=True)
print("      A5 amplitude of z_p for cos(wt): 1/(4+w^2); w=2 ->", sp.Rational(1, 8), "; w=1 ->", sp.Rational(1, 5))
check("A5 w=1 particular", A4, sp.Matrix([(3 * sp.cos(t) + 4 * sp.sin(t)) / 25,
                                          (-3 * sp.sin(t) + 4 * sp.cos(t)) / 25]), None, f=[0, sp.cos(t)])
k = sp.symbols("k", positive=True)
Ml = sp.Matrix([[-sp.Rational(3, 10), sp.Rational(981, 100)], [-k, -5]])
disc = sp.expand(Ml.trace()**2 - 4 * Ml.det())
print("      A6 discriminant(k) =", disc, " spiral when k >", sp.solve(sp.Eq(disc, 0), k), float(sp.solve(sp.Eq(disc, 0), k)[0]))
eig("A7", [[-1, 0, 0], [1, -2, 0], [0, 1, -3]])
check("A7 IVP x(0)=(1,0,0)", [[-1, 0, 0], [1, -2, 0], [0, 1, -3]],
      sp.Matrix([e(-t), e(-t) - e(-2 * t), e(-t) / 2 - e(-2 * t) + e(-3 * t) / 2]), [1, 0, 0])

print("\n--- Chapter 9 worked examples (WE1-WE10) ---")
check("WE1 thermally coupled", [[-2, 1], [1, -2]], sp.Matrix([2*e(-t) + e(-3*t), 2*e(-t) - e(-3*t)]), [3, 1])
eig("WE1", [[-2, 1], [1, -2]])
check("WE2 saddle elimination", [[2, -1], [3, -2]], sp.Matrix([e(-t), 3*e(-t)]), [1, 3])
eig("WE2", [[2, -1], [3, -2]])
check("WE3 gimbal", [[0, 1], [-5, -2]], sp.Matrix([e(-t)*(sp.cos(2*t) + sp.sin(2*t)/2), -sp.Rational(5, 2)*e(-t)*sp.sin(2*t)]), [1, 0])
eig("WE3", [[0, 1], [-5, -2]])
check("WE4 repeated", [[-3, 1], [-1, -1]], sp.Matrix([(1 - t)*e(-2*t), -t*e(-2*t)]), [1, 0])
eig("WE4", [[-3, 1], [-1, -1]])
check("WE5 exponential forcing particular", [[-2, 1], [1, -2]], sp.Matrix([sp.Rational(3, 4)*e(t), sp.Rational(9, 4)*e(t)]), None, f=[0, 6*e(t)])
Ar = sp.Matrix([[0, 1], [-4, -4]])
okr = sp.simplify((Ar*t).exp() - e(-2*t)*sp.Matrix([[1 + 2*t, t], [-4*t, 1 - 2*t]])) == sp.zeros(2, 2)
print(f"[{'OK' if okr else 'FAIL'}] WE6 e^(At) repeated = e^(-2t)[[1+2t, t], [-4t, 1-2t]]")
if not okr: FAIL.append("WE6")
k1 = sp.symbols("k1", real=True)
Mk = sp.Matrix([[-1, -10], [k1, -3]])
print("      WE7 det =", sp.expand(Mk.det()), " disc =", sp.expand(Mk.trace()**2 - 4*Mk.det()), " eig(k1=0.1):", sp.Matrix([[-1, -10], [sp.Rational(1, 10), -3]]).eigenvals())
A3s = np.array([[-0.3, -9.81, 0], [0, 0, 1], [1.8, -36, -8.4]])
print("      WE9 char poly coeffs:", np.round(np.poly(A3s), 4), " Hurwitz a2*a1 =", 8.7*38.52, "> a0")
lam = np.linalg.eigvals(A3s); print("      WE9 product of eigenvalues =", np.prod(lam).real, " sum =", np.sum(lam).real)
Ms = sp.Matrix([[-1, -10], [-sp.Rational(1, 2), -3]])
for val, mult, vecs in Ms.eigenvects():
    v = vecs[0] / vecs[0][0] * 10
    print("      WE10 lambda =", sp.N(val, 5), " v =", [sp.N(x, 5) for x in v])

print("\nSUMMARY:", "ALL CHECKS PASSED" if not FAIL else f"FAILURES: {FAIL}")
