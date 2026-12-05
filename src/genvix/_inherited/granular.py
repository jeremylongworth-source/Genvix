"""Original 2D soft-disc contact model. No angular DOF; effective sliding friction.
Not calibrated DEM for real sand. SI-like illustrative units, mass normalized.
"""
import numpy as np
from numba import njit

@njit(cache=True)
def integrate(r, birth, feed, mu=.65, dt=.0005, duration=8., fps=30, k=450000., floor_mu=.65, width=4.0):
    n=len(r); steps=int(round(duration/dt)); stride=int(round(1/(fps*dt))); frames=int(round(duration*fps));
    # Choose exact sample times via round(frame/fps/dt) (not a rounded constant stride).
    out=np.zeros((frames,n,2)); counts=np.zeros(frames,np.int32); vel_rms=np.zeros(frames); max_overlap=np.zeros(frames)
    p=np.zeros((n,2)); v=np.zeros((n,2)); f=np.zeros((n,2)); mass=(r/.029)**2
    hist=np.zeros((n,n),np.float32); seen=np.full((n,n),-2,np.int32); floorhist=np.zeros(n); cell=.08; nx=int(2*width/cell)+4; nz=64
    head=np.empty(nx*nz,np.int32); nxt=np.empty(n,np.int32); active=0; frame=0; peak=0.; wall_hits=0; contacts=0; max_speed=0.
    for s in range(steps+1):
        t=s*dt
        while active<n and birth[active]<=t+1e-12:
            p[active,0]=feed[active,0];p[active,1]=feed[active,1];v[active,0]=feed[active,2];v[active,1]=-2.4;active+=1
        if frame<frames and s==int(round(frame/fps/dt)):
            out[frame]=p; counts[frame]=active;vel_rms[frame]=np.sqrt(np.sum(v[:active]**2)/max(1,active));max_overlap[frame]=peak;frame+=1
        if s==steps:break
        head[:]=-1
        for i in range(active):
            x,z=p[i];ix=max(0,min(nx-1,int((x+width+.08)/cell)));iz=max(0,min(nz-1,int(z/cell))); c=ix+nx*iz;nxt[i]=head[c];head[c]=i
            f[i,0]=-.10*mass[i]*v[i,0];f[i,1]=-9.81*mass[i]-.10*mass[i]*v[i,1]
        for i in range(active):
            x,z=p[i];ix=max(0,min(nx-1,int((x+width+.08)/cell)));iz=max(0,min(nz-1,int(z/cell)))
            overlap=r[i]-z
            if overlap>0:
                fn=max(0.,k*overlap-350*v[i,1]);floorhist[i]+=v[i,0]*dt;ft=max(-floor_mu*fn,min(floor_mu*fn,-.35*k*floorhist[i]-35*v[i,0]));floorhist[i]=(-ft-35*v[i,0])/(.35*k);f[i,0]+=ft;f[i,1]+=fn;peak=max(peak,overlap)
            else:floorhist[i]=0.
            if abs(x)>width-r[i]:
                wall_hits+=1;sign=1. if x>0 else -1.;f[i,0]-=sign*max(0.,k*(abs(x)-width+r[i])+350*sign*v[i,0])
            for cz in range(max(0,iz-1),min(nz,iz+2)):
                for cx in range(max(0,ix-1),min(nx,ix+2)):
                    j=head[cx+nx*cz]
                    while j>=0:
                        if j>i:
                            dx=p[j,0]-x;dz=p[j,1]-z;rr=r[i]+r[j];d2=dx*dx+dz*dz
                            if d2<rr*rr and d2>1e-20:
                                dist=np.sqrt(d2);nx0=dx/dist;nz0=dz/dist;delta=rr-dist;dvx=v[j,0]-v[i,0];dvz=v[j,1]-v[i,1];vn=dvx*nx0+dvz*nz0;vt=-dvx*nz0+dvz*nx0
                                fn=max(0.,k*delta-290*vn);h=hist[i,j] if seen[i,j]==s-1 else 0.;h+=vt*dt;ft=max(-mu*fn,min(mu*fn,.35*k*h+25*vt));hist[i,j]=(ft-25*vt)/(.35*k);seen[i,j]=s
                                fx=-fn*nx0-ft*nz0;fz=-fn*nz0+ft*nx0;f[i,0]+=fx;f[i,1]+=fz;f[j,0]-=fx;f[j,1]-=fz;peak=max(peak,delta);contacts+=1
                        j=nxt[j]
        for i in range(active):
            v[i]+=dt*f[i]/mass[i];p[i]+=dt*v[i];max_speed=max(max_speed,np.sqrt(np.sum(v[i]**2)))
    return out,counts,vel_rms,max_overlap,np.array([peak,wall_hits,contacts,max_speed])

def initial(n=780,seed=100):
    rng=np.random.default_rng(seed);r=rng.uniform(.025,.033,n);birth=np.arange(n)/160.;feed=np.column_stack([(np.arange(n)%5-2)*.092+rng.uniform(-.004,.004,n),np.full(n,2.65),rng.normal(0,.025,n)])
    return r,birth,feed
