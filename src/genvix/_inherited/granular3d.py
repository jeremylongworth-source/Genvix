"""Small-scale 3D soft-sphere DEM, SI units. Fixed planes; no static friction history."""
from dataclasses import dataclass
import numpy as np
from numba import njit

@dataclass(frozen=True)
class Contact:
    stiffness: float = 20000.
    damping_ratio: float = .18
    tangent_damping: float = 1.
    friction: float = .45

@njit(cache=True)
def cross(a,b):
    return np.array([a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]])

@njit(cache=True)
def law(n,rel,delta,m,k,zeta,ct,mu):
    vn=np.dot(rel,n);fn=max(0.,k*delta-2*zeta*np.sqrt(k*m)*vn)
    vt=rel-vn*n;speed=np.sqrt(np.dot(vt,vt))
    return fn*n-min(ct,mu*fn/max(speed,1e-30))*vt

@njit(cache=True)
def integrate(p,v,w,q,r,m,normals,offsets,g,k,zeta,ct,mu,dt,steps,stride):
    N=len(r);I=.4*m*r*r;F=steps//stride+1
    pos=np.empty((F,N,3));vel=np.empty_like(pos);spin=np.empty_like(pos);orient=np.empty((F,N,4))
    peak=0.;pairs=0;walls=0
    for s in range(steps+1):
        if s%stride==0:
            a=s//stride;pos[a]=p;vel[a]=v;spin[a]=w;orient[a]=q
        if s==steps:break
        force=m.reshape((N,1))*g; torque=np.zeros((N,3))
        for i in range(N):
            for j in range(i+1,N):
                dx=p[i,0]-p[j,0];dy=p[i,1]-p[j,1];dz=p[i,2]-p[j,2];d2=dx*dx+dy*dy+dz*dz;rr=r[i]+r[j]
                if d2>=rr*rr:continue
                if d2<1e-24:raise ValueError('coincident centers during integration')
                dist=np.sqrt(d2);n=np.array([dx,dy,dz])/dist;delta=rr-dist
                # Shared contact point along center line ensures internal torque balance.
                ai=-n*(dist*r[i]/rr);aj=n*(dist*r[j]/rr)
                rel=v[i]+cross(w[i],ai)-v[j]-cross(w[j],aj)
                f=law(n,rel,delta,m[i]*m[j]/(m[i]+m[j]),k,zeta,ct,mu)
                force[i]+=f;force[j]-=f;torque[i]+=cross(ai,f);torque[j]-=cross(aj,f)
                peak=max(peak,delta/min(r[i],r[j]));pairs+=1
            for a in range(len(offsets)):
                n=normals[a];d=np.dot(p[i],n)-offsets[a];delta=r[i]-d
                if delta<=0:continue
                arm=-n*max(0.,d);rel=v[i]+cross(w[i],arm)
                f=law(n,rel,delta,m[i],k,zeta,ct,mu)
                force[i]+=f;torque[i]+=cross(arm,f);peak=max(peak,delta/r[i]);walls+=1
        for i in range(N):
            v[i]+=dt*force[i]/m[i];w[i]+=dt*torque[i]/I[i];p[i]+=dt*v[i]
            qw=q[i,0];qv=q[i,1:].copy();wi=w[i]
            q[i,0]-=.5*dt*np.dot(wi,qv);q[i,1:]+=.5*dt*(qw*wi+cross(wi,qv));q[i]/=np.sqrt(np.dot(q[i],q[i]))
    return pos,vel,spin,orient,peak,pairs,walls

def simulate(positions,radii,*,velocities=None,angular_velocities=None,orientations=None,density=2500.,planes=(),gravity=(0,0,-9.81),contact=Contact(),dt=1/12000,duration=2.,fps=30):
    """Samples include both endpoints. Plane normals into allowed half-space n·x>=offset.
    Scalar-first quaternions, world-frame spin. O(N²) pair search; development fixtures only.
    """
    p=np.array(positions,dtype=float,order='C',copy=True);r=np.array(radii,dtype=float,order='C',copy=True);N=len(r)
    def state(x,shape):return np.zeros(shape) if x is None else np.array(x,dtype=float,order='C',copy=True)
    v=state(velocities,(N,3));w=state(angular_velocities,(N,3));q=state(orientations,(N,4))
    if orientations is None:q[:,0]=1
    if N==0 or p.shape!=(N,3) or r.shape!=(N,) or v.shape!=p.shape or w.shape!=p.shape or q.shape!=(N,4):raise ValueError('invalid state dimensions')
    if not all(np.isfinite(x).all() for x in (p,r,v,w,q)) or np.any(r<=0) or np.any(np.linalg.norm(q,axis=1)<1e-12):raise ValueError('invalid state values')
    if not np.isfinite([density,dt,duration,fps,contact.stiffness,contact.damping_ratio,contact.tangent_damping,contact.friction]).all() or min(density,dt,duration,fps,contact.stiffness)<=0 or min(contact.damping_ratio,contact.tangent_damping,contact.friction)<0:raise ValueError('invalid parameters')
    for i in range(N):
        if np.any(np.linalg.norm(p[i+1:]-p[i],axis=1)<1e-12):raise ValueError('coincident centers')
    m=4*np.pi/3*r**3*density;q/=np.linalg.norm(q,axis=1)[:,None]
    stride=round(1/(fps*dt));frames=round(duration*fps)
    if stride<1 or frames<1 or abs(stride*dt*fps-1)>1e-10 or abs(frames-duration*fps)>1e-9:raise ValueError('incompatible timestep / duration / sample rate')
    if dt*np.sqrt(2*contact.stiffness/m.min())>.12:raise ValueError('timestep exceeds normal spring stability guard')
    normals=np.array([x[0] for x in planes],float).reshape(-1,3);offsets=np.array([x[1] for x in planes],float);g=np.array(gravity,float)
    if g.shape!=(3,) or not all(np.isfinite(x).all() for x in (normals,offsets,g)) or np.any(abs(np.linalg.norm(normals,axis=1)-1)>1e-10):raise ValueError('planes require finite unit normals')
    d=integrate(p,v,w,q,r,m,normals,offsets,g,contact.stiffness,contact.damping_ratio,contact.tangent_damping,contact.friction,dt,frames*stride,stride)
    if not all(np.isfinite(x).all() for x in d[:4]):raise FloatingPointError('nonfinite state')
    return dict(time=np.arange(frames+1)/fps,positions=d[0],velocities=d[1],angular_velocities=d[2],orientations=d[3],masses=m,radii=r,max_relative_overlap=float(d[4]),pair_contact_steps=int(d[5]),plane_contact_steps=int(d[6]))
