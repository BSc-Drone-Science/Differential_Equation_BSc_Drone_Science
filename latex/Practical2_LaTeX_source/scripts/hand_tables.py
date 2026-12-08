"""Print every hand-calculation table used in the manual (verification source)."""
import numpy as np, odelib as L
np.set_printoptions(precision=8)
print("=== Ex A: y'=t+y, y(0)=1, h=0.1; exact 2e^t-t-1")
f=lambda t,y: t+y
for r in L.rk4_trace(f,0,[1],0.1,3):
    i,t,y,k1,k2,k3,k4,yn=r
    ex=2*np.exp(t+0.1)-(t+0.1)-1
    print(i,f"t={t:.1f} y={y[0]:.6f} k1={k1[0]:.6f} k2={k2[0]:.6f} k3={k3[0]:.6f} k4={k4[0]:.6f} ynext={yn[0]:.6f} exact={ex:.6f} err={abs(ex-yn[0]):.2e}")
for m in ['Euler','Heun','RK4']:
    t,y=L.solve(f,0,[1],0.1,3,m); print(m,[f"{v:.6f}" for v in y[:,0]])
print("exact",[f"{2*np.exp(t)-t-1:.6f}" for t in [0,0.1,0.2,0.3]])
print("=== Ex B: v'=2.19-0.05 v^2, v(0)=0, h=0.5 (m=2,T=24,k=0.1)")
a=(24-2*L.G)/2; b=0.1/2; print('a',a,'b',b,'vT',np.sqrt(a/b))
fv=lambda t,v: a-b*v*np.abs(v)
for r in L.rk4_trace(fv,0,[0],0.5,3):
    i,t,y,k1,k2,k3,k4,yn=r
    w=np.sqrt(a*b); ex=np.sqrt(a/b)*np.tanh(w*(t+0.5))
    print(i,f"t={t:.1f} v={y[0]:.6f} k1={k1[0]:.6f} k2={k2[0]:.6f} k3={k3[0]:.6f} k4={k4[0]:.6f} vnext={yn[0]:.6f} exact={ex:.6f} err={abs(ex-yn[0]):.2e}")
t,y=L.solve(fv,0,[0],0.5,3,'Euler'); print('Euler',y[:,0])
print("=== Ex C: system z'=v, v'=a-b v|v| (same a,b), h=0.5")
F=lambda t,y: np.array([y[1], a-b*y[1]*abs(y[1])])
for r in L.rk4_trace(F,0,[0,0],0.5,2):
    i,t,y,k1,k2,k3,k4,yn=r
    w=np.sqrt(a*b); T=t+0.5
    print(i,f"t={t}",'y',y,'k1',k1,'k2',k2,'k3',k3,'k4',k4,'ynext',yn,'exact z',np.log(np.cosh(w*T))/b,'v',np.sqrt(a/b)*np.tanh(w*T))
print("=== Ex D: linear climb, m=1.5,T=18,c=0.5, h=1, 2 steps")
lc=L.LinearClimb()
for r in L.rk4_trace(lc.fv,0,[0],1.0,2):
    i,t,y,k1,k2,k3,k4,yn=r
    print(i,f"t={t} v={y[0]:.6f} k1={k1[0]:.6f} k2={k2[0]:.6f} k3={k3[0]:.6f} k4={k4[0]:.6f} vnext={yn[0]:.6f} exact={lc.exact(t+1):.6f}")
print("=== Ex E: y'=y-t^2+1, y(0)=0.5, h=0.2 (Burden-Faires test), 2 steps; exact (t+1)^2-0.5e^t")
g=lambda t,y: y-t**2+1
for r in L.rk4_trace(g,0,[0.5],0.2,2):
    i,t,y,k1,k2,k3,k4,yn=r; T=t+0.2
    print(i,f"t={t:.1f} y={y[0]:.6f} k1={k1[0]:.6f} k2={k2[0]:.6f} k3={k3[0]:.6f} k4={k4[0]:.6f} ynext={yn[0]:.6f} exact={(T+1)**2-0.5*np.exp(T):.6f}")
print("=== Ex F: motor failure fall, m=1.5,k=0.05 (b=1/30), h=0.5, 2 steps; v'=-g+b v^2 (v<0)")
fa=L.Fall()
for r in L.rk4_trace(fa.f,0,[0,0],0.5,2):
    i,t,y,k1,k2,k3,k4,yn=r; z,v=fa.exact(t+0.5)
    print(i,t,'y',y,'k1',k1,'k2',k2,'k3',k3,'k4',k4,'yn',yn,'exact',z,v)
print('vT fall',fa.vT)
