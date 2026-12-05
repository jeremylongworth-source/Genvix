"""Deterministic RK4 integration of passive tracers in a prescribed velocity field.
Not a Navier-Stokes solver. No particle forces, collisions or feedback.
"""
import numpy as np

def rk4_step(velocity, x, t, dt):
    x=np.asarray(x,dtype=np.float64)
    k1=velocity(x,t); k2=velocity(x+dt*k1/2,t+dt/2)
    k3=velocity(x+dt*k2/2,t+dt/2); k4=velocity(x+dt*k3,t+dt)
    y=x+dt*(k1+2*k2+2*k3+k4)/6
    if not np.isfinite(y).all():raise ValueError('nonfinite tracer state')
    return y

def integrate(velocity, initial, fps, frames, substeps=4):
    if fps<=0 or frames<1 or substeps<1:raise ValueError('invalid timing')
    x=np.array(initial,dtype=np.float64,copy=True); out=[x.copy()];dt=1/(fps*substeps)
    for i in range(1,frames):
        for j in range(substeps):x=rk4_step(velocity,x,((i-1)*substeps+j)*dt,dt)
        out.append(x.copy())
    return np.stack(out)
