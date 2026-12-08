"""Compute every number quoted in the problem bank, answer key and tables."""
import numpy as np, odelib as L
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
G=L.G
def rk(f,y0,h,n,t0=0,m='RK4'): return L.solve(f,t0,y0,h,n,m)[1]
print("B1", rk(lambda t,y:-2*y,[1],0.1,1)[-1], np.exp(-0.2))
print("B2", rk(lambda t,y:1+y**2,[0],0.2,1)[-1], np.tan(0.2))
print("B3", rk(lambda t,y:y-t,[2],0.5,1)[-1], np.exp(.5)+1.5)
print("B4 heun", rk(lambda t,y:-y+t,[1],0.1,2,m='Heun')[:,0], [t-1+2*np.exp(-t) for t in (0.1,0.2)])
F=lambda t,y: np.array([y[1], -3*y[1]-2*y[0]])
print("B5", rk(F,[1,0],0.1,1)[-1], 2*np.exp(-.1)-np.exp(-.2), -2*np.exp(-.1)+2*np.exp(-.2))
# I1
m,T,c=1.2,15,0.4; fv=lambda t,v:(T-m*G-c*v)/m; vT=(T-m*G)/c; tau=m/c
print("I1", rk(fv,[0],0.5,2)[:,0], [vT*(1-np.exp(-t/tau)) for t in (0.5,1)], 'vT',vT,'tau',tau)
a=(12-1*G)/1; b=0.04; fq=lambda t,v:a-b*v*abs(v); vT=np.sqrt(a/b); w=np.sqrt(a*b)
print("I2 a",a,"vT",vT, rk(fq,[0],0.5,2)[:,0], [vT*np.tanh(w*t) for t in (0.5,1)])
y1=rk(lambda t,y:-2*y,[1],0.2,5)[-1,0]; y2=rk(lambda t,y:-2*y,[1],0.1,10)[-1,0]
print("I3", y1,y2,"est err of y2",(y2-y1)/15,"true err", np.exp(-2)-y2, "richardson", y2+(y2-y1)/15)
print("I4", rk(lambda t,u:-0.02*u*abs(u),[10],1,1)[-1], 10/1.2)
R=lambda x:1+x+x**2/2+x**3/6+x**4/24
xb=brentq(lambda x:R(x)-1,-3,-2.5); print("RK4 real boundary",xb, "I5 hmax",-xb/50)
# imag boundary
yb=brentq(lambda y:abs(R(1j*y))-1,2,3); print("imag boundary",yb, 2*np.sqrt(2))
fa=L.Fall(); b=fa.b; vT=fa.vT
t_imp=vT/G*np.arccosh(np.exp(100*b)); v_imp=vT*np.tanh(G*t_imp/vT)
print("A3 exact impact t",t_imp,"speed",v_imp)
# RK4 with h=0.1 then linear interpolation of crossing
t,y=L.solve(fa.f,0,[100,0],0.1,100,'RK4'); i=np.argmax(y[:,0]<0)
ti=t[i-1]+(0-y[i-1,0])*(t[i]-t[i-1])/(y[i,0]-y[i-1,0]); print("A3 rk4 interp",ti, "v at i", y[i,1])
up=lambda t,y: np.array([y[1], -G-b*y[1]*abs(y[1])])
zmax=np.log(1+b*15**2/G)/(2*b); tap=vT/G*np.arctan(15/vT); print("A5 exact zmax",zmax,"tapex",tap)
t,y=L.solve(up,0,[0,15],0.01,300,'RK4'); j=np.argmax(y[:,1]<0); print("A5 rk4 zmax~",y[:,0].max(), "t apex~", t[j-1]+y[j-1,1]/(y[j-1,1]-y[j,1])*0.01)
rp=L.Ramp(); print("ramp kink t",(rp.Tmax-rp.T0)/rp.r)
# C2 terminal velocity
T,th=19,np.radians(20); Fx=T*np.sin(th); Fz=T*np.cos(th)-1.5*G; V=np.sqrt(np.hypot(Fx,Fz)/0.05)
print("C2 V",V,"u",Fx/(0.05*V),"w",Fz/(0.05*V),"flight angle",np.degrees(np.arctan2(Fz,Fx)))
# C3 solve_ivp nfev
c=L.Climb()
for tol in [1e-3,1e-6,1e-9]:
    s=solve_ivp(c.f,(0,10),[0,0],rtol=tol,atol=tol*1e-2); z,v=c.exact(10)
    print("C3 RK45 rtol",tol,"nfev",s.nfev,"err z",abs(s.y[0,-1]-z))
# climb table h=1 (z, v) Euler, RK4, exact
c=L.Climb()
te,ye=L.solve(c.f,0,[0,0],1,10,'Euler'); tr,yr=L.solve(c.f,0,[0,0],1,10,'RK4'); z,v=c.exact(tr)
print("CLIMB TABLE t | zE zR zX | vE vR vX")
for i in range(11): print(f"{i} & {ye[i,0]:.4f} & {yr[i,0]:.4f} & {z[i]:.4f} & {ye[i,1]:.4f} & {yr[i,1]:.4f} & {v[i]:.4f} \\\\")
# linear drag table h=1 Euler/Heun/RK4/exact
lc=L.LinearClimb(); print("LIN TABLE")
E=rk(lc.fv,[0],1,10,m='Euler');H=rk(lc.fv,[0],1,10,m='Heun');K=rk(lc.fv,[0],1,10)
for i in range(11): print(f"{i} & {E[i,0]:.4f} & {H[i,0]:.4f} & {K[i,0]:.4f} & {lc.exact(i):.4f} & {abs(K[i,0]-lc.exact(i)):.1e}\\\\")
# coast table
co=L.Coast(); t,y=L.solve(co.f,0,[0,co.u0],2,10,'RK4'); t2,y2=L.solve(co.f,0,[0,co.u0],2,10,'Euler'); x,u=co.exact(t)
print("COAST b",co.b)
for i in range(0,11,1): print(f"{t[i]:.0f} & {y2[i,1]:.4f} & {y[i,1]:.4f} & {u[i]:.4f} & {y2[i,0]:.3f} & {y[i,0]:.3f} & {x[i]:.3f}\\\\")
# fall table
t,y=L.solve(fa.f,0,[0,0],0.5,12,'RK4'); z,v=fa.exact(t)
print("FALL")
for i in range(0,13,2): print(f"{t[i]:.1f} & {-y[i,0]:.4f} & {-z[i]:.4f} & {-y[i,1]:.4f} & {-v[i]:.4f} \\\\")
# ramp table
t,y=L.solve(rp.f,0,[0,0],0.1,150,'RK4'); ref=solve_ivp(rp.f,(0,15),[0,0],method='DOP853',rtol=1e-11,atol=1e-12,dense_output=True)
print("RAMP")
for tt in [0,2.5,5,7.5,10,12.5,15]:
    i=int(round(tt/0.1)); r=ref.sol(tt); print(f"{tt} & {rp.thrust(tt):.3f} & {y[i,0]:.4f} & {r[0]:.4f} & {y[i,1]:.4f} & {r[1]:.4f}\\\\")
