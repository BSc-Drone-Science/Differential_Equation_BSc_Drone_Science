"""Check every answer in the problem bank and worked examples with SymPy."""
import sympy as sp
x, t, C = sp.symbols('x t C')
y = sp.Function('y')
E = sp.E
def chk(name, P, Q, sol, var=x, ic=None):
    # residual of y' + P y - Q
    r = sp.simplify(sp.diff(sol, var) + P*sol - Q)
    ok = (r == 0)
    if ic is not None:
        ok = ok and sp.simplify(sol.subs(var, ic[0]) - ic[1]) == 0
    print(f"{name:5s} {'OK ' if ok else 'FAIL'}  residual={r}")
B = [
 ("B1", 3, 6, 2 + C*sp.exp(-3*x)),
 ("B2", -2, sp.exp(x), -sp.exp(x) + C*sp.exp(2*x)),
 ("B3", 1, sp.exp(-x), (x + C)*sp.exp(-x)),
 ("B4", 2*x, 0, C*sp.exp(-x**2)),
 ("B5", 2*x, 2*x, 1 + C*sp.exp(-x**2)),
 ("B6", 1/x, 3*x, x**2 + C/x),
 ("B7", -1, 2, 3*sp.exp(x) - 2, x, (0, 1)),
 ("B8", 4, 8, 2*(1 - sp.exp(-4*x)), x, (0, 0)),
 ("B9", sp.Rational(1,2), 0, 10*sp.exp(-t/2), t, (0, 10)),
 ("B10", 2/x, 4*x, x**2 + C/x**2),
 ("B11", 1, x, x - 1 + C*sp.exp(-x)),
 ("B12", 5, 5, 1 + 2*sp.exp(-5*x), x, (0, 3)),
 ("I1", sp.tan(x), sp.sec(x), sp.sin(x) + C*sp.cos(x)),
 ("I2", sp.cot(x), 2*sp.cos(x), sp.sin(x) + C/sp.sin(x)),
 ("I3", -1/x, x*sp.log(x), x**2*sp.log(x) - x**2 + C*x),
 ("I4", 1, sp.sin(x), (sp.sin(x) - sp.cos(x))/2 + C*sp.exp(-x)),
 ("I5", 2, x*sp.exp(-2*x), (x**2/2 + 1)*sp.exp(-2*x), x, (0, 1)),
 ("I6", 2*x/(1+x**2), 4*x**3/(1+x**2), (x**4 + C)/(1 + x**2)),
 ("I7", -3, sp.exp(3*x), (x + 2)*sp.exp(3*x), x, (0, 2)),
 ("I8", 1/t, sp.cos(t), sp.sin(t) + (sp.cos(t) + C)/t, t),
 ("I9", 1/(x+1), 2, x + 1 + C/(x + 1)),
 ("I10", -1, x*sp.exp(x), (x**2/2 + C)*sp.exp(x)),
 ("I11", 1/x, sp.exp(x)/x, (sp.exp(x) - E)/x, x, (1, 0)),
 ("A5", 2*x, x, sp.Rational(1,2) - sp.Rational(5,2)*sp.exp(-x**2), x, (0, -2)),
 ("A6", -2*x, 1, sp.exp(x**2)*(1 + sp.sqrt(sp.pi)/2*sp.erf(x)), x, (0, 1)),
]
for row in B: chk(*row)
# I12: x as function of y: dx/dy - x/y = 2y^2
Y = sp.symbols('Y'); chk("I12", -1/Y, 2*Y**2, Y**3 + C*Y, Y)
# Bernoulli: check original ODEs directly
A1 = 1/(1 + C*sp.exp(x)); print("A1", sp.simplify(sp.diff(A1,x) + A1 - A1**2))
A2 = 1/(C*x - x**2); print("A2", sp.simplify(x*sp.diff(A2,x) + A2 - x**2*A2**2))
A3 = (sp.Rational(3,4)*sp.exp(x) + C*sp.exp(-3*x))**sp.Rational(1,3)
print("A3", sp.simplify(sp.diff(A3,x) + A3 - sp.exp(x)*A3**-2))
k, w, A, tt = sp.symbols('k omega A t', positive=True)
yss = A/(k**2 + w**2)*(k*sp.cos(w*tt) + w*sp.sin(w*tt)); print("A7", sp.simplify(sp.diff(yss,tt) + k*yss - A*sp.cos(w*tt)))
Qs = 2*(100 + 2*t) - 2*10**5*(100 + 2*t)**sp.Rational(-3,2)
print("A8", sp.simplify(sp.diff(Qs,t) + 3*Qs/(100 + 2*t) - 10), Qs.subs(t,0))
m, c, kk, v0 = sp.symbols('m c k v0', positive=True)
vb = 1/((1/v0 + kk/c)*sp.exp(c*t/m) - kk/c)
print("A10", sp.simplify(m*sp.diff(vb,t) + c*vb + kk*vb**2), sp.simplify(vb.subs(t,0)))
# piecewise A4
y1 = 1 - sp.exp(-x); y2 = (E - 1)*sp.exp(-x)
print("A4", sp.simplify(sp.diff(y1,x)+y1-1), sp.simplify(sp.diff(y2,x)+y2), sp.simplify(y1.subs(x,1)-y2.subs(x,1)))
# sympy dsolve spot-check of the main drone model
v = sp.Function('v'); Tn, g = sp.symbols('T g', positive=True)
print(sp.dsolve(sp.Eq(m*v(t).diff(t), Tn - m*g - c*v(t)), v(t), ics={v(0): 0}))
# Thrust ramp D8
beta = sp.symbols('beta', positive=True)
vd8 = beta/c*(t - m/c*(1 - sp.exp(-c*t/m)))
print("D8", sp.simplify(m*sp.diff(vd8,t) + c*vd8 - beta*t), vd8.subs(t,0))
# Worked-example checks
print("WE-ivp", sp.dsolve(sp.Eq(y(x).diff(x) + y(x)/x, x**2), y(x), ics={y(1): 1}))
print("WE-sin", sp.dsolve(sp.Eq(y(x).diff(x) + y(x), sp.sin(x)), y(x), ics={y(0): 2}))
