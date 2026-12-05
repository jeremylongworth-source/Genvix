"""PHY-003: prescribed rigid cylinder motion for compliant spherical DEM.
Derivative of PHY-002; fixed planes, no coupled boundary dynamics or CCD.
SI units; angular velocity is constant in world coordinates.
"""
from dataclasses import dataclass
import numpy as np
from numba import njit
from .granular3d import Contact, cross, law
from .cylinder_contact import Cylinder, surface_query

@dataclass(frozen=True)
class MovingCylinder:
    cylinder: Cylinder
    drift: tuple = (0.,0.,0.)
    amplitude: tuple = (0.,0.,0.)
    frequency: float = 0.
    phase: float = 0.
    angular_velocity: tuple = (0.,0.,0.)
    def __post_init__(self):
        if not isinstance(self.cylinder,Cylinder):raise ValueError('expected Cylinder')
        for name in ('drift','amplitude','angular_velocity'):
            v=np.asarray(getattr(self,name),float)
            if v.shape!=(3,) or not np.isfinite(v).all():raise ValueError('invalid '+name)
            object.__setattr__(self,name,tuple(v))
        if not np.isfinite([self.frequency,self.phase]).all() or self.frequency<0:raise ValueError('invalid frequency / phase')

def pose(motion,t):
    """Center, unit axis and center velocity; scalar or array of times.
    Translation starts exactly at base center; phase changes initial velocity.
    Rotation is Rodrigues rotation about the constant world omega vector.
    """
    t=np.asarray(t,float)
    if not np.isfinite(t).all():raise ValueError('invalid time')
    c=motion.cylinder;drift=np.array(motion.drift);amp=np.array(motion.amplitude);w=np.array(motion.angular_velocity)
    f=2*np.pi*motion.frequency;phi=f*t+motion.phase
    center=np.array(c.center)+t[...,None]*drift+(np.sin(phi)-np.sin(motion.phase))[...,None]*amp
    v=drift+(f*np.cos(phi))[...,None]*amp
    speed=np.linalg.norm(w);a=np.array(c.axis)
    if speed==0:axis=np.broadcast_to(a,center.shape).copy()
    else:
        u=w/speed;theta=speed*t;co=np.cos(theta)[...,None];si=np.sin(theta)[...,None]
        axis=a*co+np.cross(u,a)*si+u*np.dot(u,a)*(1-co)
    return center,axis,v

def surface_velocity(motion,t,point):
    center,_,v=pose(motion,t)
    return v+np.cross(np.array(motion.angular_velocity),np.asarray(point,float)-center)

@njit(cache=True)
def integrate_moving(p,v,w,q,r,m,normals,offsets,centers,axes,linear,omega,bounds,halves,cr,g,k,zeta,ct,mu,dt,steps,stride):
    N=len(r);I=.4*m*r*r;F=steps//stride+1
    pos=np.empty((F,N,3));vel=np.empty_like(pos);spin=np.empty_like(pos);orient=np.empty((F,N,4))
    peak=0.;pairs=0;walls=0; rods=0; rod_peak=0.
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
            for a in range(len(cr)):
                d,n=surface_query(p[i],centers[s,a],axes[s,a],halves[a],cr[a])
                if d<=0:raise ValueError('particle center entered cylinder; reduce timestep / overlap')
                delta=r[i]-d
                if delta<=0:continue
                arm=-n*d;rel=v[i]+cross(w[i],arm)-linear[s,a]-cross(omega[a],p[i]+arm-centers[s,a])
                f=law(n,rel,delta,m[i],k,zeta,ct,mu)
                force[i]+=f;torque[i]+=cross(arm,f);peak=max(peak,delta/r[i]);rod_peak=max(rod_peak,delta/r[i]);rods+=1
        for i in range(N):
            v[i]+=dt*force[i]/m[i];w[i]+=dt*torque[i]/I[i]
            for a in range(len(cr)):
                if dt*(np.sqrt(np.dot(v[i],v[i]))+bounds[a])>.1*min(r[i],cr[a],halves[a]):
                    raise ValueError('relative step displacement exceeds conservative guard')
            p[i]+=dt*v[i]
            for a in range(len(cr)):
                d,_=surface_query(p[i],centers[s+1,a],axes[s+1,a],halves[a],cr[a])
                if d<=0:raise ValueError('particle center entered cylinder; reduce timestep / overlap')
            qw=q[i,0];qv=q[i,1:].copy();wi=w[i]
            q[i,0]-=.5*dt*np.dot(wi,qv);q[i,1:]+=.5*dt*(qw*wi+cross(wi,qv));q[i]/=np.sqrt(np.dot(q[i],q[i]))
    return pos,vel,spin,orient,peak,pairs,walls,rods,rod_peak

def simulate(positions,radii,*,velocities=None,angular_velocities=None,orientations=None,density=2500.,planes=(),cylinders=(),gravity=(0,0,-9.81),contact=Contact(),dt=1/12000,duration=2.,fps=30):
    """Samples include both endpoints. Cylinders may have prescribed rigid motion; units SI.
    Plane normals into allowed half-space n·x>=offset.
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
    cylinders=tuple(cylinders)
    if any(not isinstance(c,(Cylinder,MovingCylinder)) for c in cylinders):raise ValueError('expected Cylinder or MovingCylinder')
    motions=tuple(c if isinstance(c,MovingCylinder) else MovingCylinder(c) for c in cylinders)
    steps=frames*stride
    if (steps+1)*max(1,len(motions))*9*8>128*1024**2:raise ValueError('pose history exceeds 128 MiB development limit')
    t=np.arange(steps+1,dtype=float)*dt
    centers=np.empty((steps+1,len(motions),3));axes=np.empty_like(centers);linear=np.empty_like(centers)
    omega=np.array([c.angular_velocity for c in motions],float).reshape(-1,3)
    halves=np.array([c.cylinder.half_length for c in motions],float);cr=np.array([c.cylinder.radius for c in motions],float)
    bounds=np.array([np.linalg.norm(c.drift)+2*np.pi*c.frequency*np.linalg.norm(c.amplitude)+np.linalg.norm(c.angular_velocity)*np.hypot(c.cylinder.radius,c.cylinder.half_length) for c in motions])
    for a,c in enumerate(motions):
        centers[:,a],axes[:,a],linear[:,a]=pose(c,t)
    if not all(np.isfinite(x).all() for x in (centers,axes,linear,bounds)):raise ValueError('nonfinite pose history')
    for i in range(N):
        for a in range(len(cr)):
            d0,_=surface_query(p[i],centers[0,a],axes[0,a],halves[a],cr[a])
            if d0<=0:raise ValueError('initial center inside or on cylinder')
    d=integrate_moving(p,v,w,q,r,m,normals,offsets,centers,axes,linear,omega,bounds,halves,cr,g,contact.stiffness,contact.damping_ratio,contact.tangent_damping,contact.friction,dt,frames*stride,stride)
    if not all(np.isfinite(x).all() for x in d[:4]):raise FloatingPointError('nonfinite state')
    return dict(time=np.arange(frames+1)/fps,positions=d[0],velocities=d[1],angular_velocities=d[2],orientations=d[3],masses=m,radii=r,max_relative_overlap=float(d[4]),pair_contact_steps=int(d[5]),plane_contact_steps=int(d[6]),cylinder_contact_steps=int(d[7]),max_cylinder_relative_overlap=float(d[8]),cylinder_centers=centers[::stride].copy(),cylinder_axes=axes[::stride].copy(),cylinder_linear_velocities=linear[::stride].copy())
