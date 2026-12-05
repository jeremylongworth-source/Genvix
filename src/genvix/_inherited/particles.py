"""Deterministic display particles. No fluid, combustion or electrostatic solver."""
from dataclasses import dataclass
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk

@dataclass(frozen=True)
class ParticleState:
    xyz: np.ndarray
    radius: np.ndarray
    rgba: np.ndarray
    def validate(self):
        n=len(self.xyz)
        if self.xyz.shape!=(n,3) or self.radius.shape!=(n,) or self.rgba.shape!=(n,4): raise ValueError('invalid shapes')
        if not np.isfinite(self.xyz).all() or not np.isfinite(self.radius).all() or np.any(self.radius<=0): raise ValueError('invalid position/radius')
        if self.rgba.dtype!=np.uint8: raise ValueError('rgba must be uint8')
        return n

class GaussianCloud:
    """Fixed-capacity point sprites. Reuses VTK arrays and point topology."""
    def __init__(self,n,emissive=False):
        if not isinstance(n,int) or n<1: raise ValueError('positive capacity required')
        self.n=n; self.xyz=np.zeros((n,3),np.float32);self.radius=np.ones(n,np.float32);self.rgba=np.zeros((n,4),np.uint8)
        self.p=vtk.vtkPoints(); self.vxyz=numpy_to_vtk(self.xyz,deep=False);self.p.SetData(self.vxyz)
        self.pd=vtk.vtkPolyData();self.pd.SetPoints(self.p)
        # one vertex per point
        offsets=numpy_to_vtk(np.arange(n+1,dtype=np.int64),deep=True,array_type=vtk.VTK_ID_TYPE)
        ids=numpy_to_vtk(np.arange(n,dtype=np.int64),deep=True,array_type=vtk.VTK_ID_TYPE)
        cells=vtk.vtkCellArray();cells.SetData(offsets,ids);self.pd.SetVerts(cells)
        self.vradius=numpy_to_vtk(self.radius,deep=False);self.vradius.SetName('radius');self.pd.GetPointData().AddArray(self.vradius)
        self.vrgba=numpy_to_vtk(self.rgba,deep=False);self.vrgba.SetName('rgba');self.pd.GetPointData().SetScalars(self.vrgba)
        self.mapper=vtk.vtkPointGaussianMapper();self.mapper.SetInputData(self.pd);self.mapper.SetScaleArray('radius');self.mapper.SetScaleFactor(1.);self.mapper.SetEmissive(emissive);self.mapper.SetColorModeToDirectScalars();self.mapper.ScalarVisibilityOn()
        self.actor=vtk.vtkActor();self.actor.SetMapper(self.mapper)
    def update(self,state):
        if state.validate()!=self.n: raise ValueError('capacity mismatch')
        self.xyz[:]=state.xyz;self.radius[:]=state.radius;self.rgba[:]=state.rgba
        for a in (self.vxyz,self.vradius,self.vrgba,self.p,self.pd):a.Modified()

class Emitter:
    """Seeded cyclic kinematic emitter, arbitrary visual units. Seekable without integration."""
    def __init__(self,n,seed=1):
        if n<1:raise ValueError('positive capacity')
        r=np.random.default_rng(seed);self.n=n;self.phase=r.random(n);self.theta=r.uniform(0,2*np.pi,n);self.rad=np.sqrt(r.random(n));self.speed=r.uniform(.75,1.25,n);self.wiggle=r.uniform(0,2*np.pi,n)
    def sample(self,t,kind):
        if not np.isfinite(t):raise ValueError('finite time')
        u=(self.phase+t)%1; th=self.theta+2.2*u; fade=np.sin(np.pi*u)**.75
        if kind=='flame':
            r=(.25*(1-u)+.035)*self.rad;z=2.4*u*self.speed; x=r*np.cos(th)+.22*u*np.sin(8*u+self.wiggle)+.12*np.sin(9*u+4*t)*u; y=r*np.sin(th); size=.028+.055*u;rgb=np.stack([.42*np.ones(self.n),.30*(1-u)+.035,.12*(1-u)**3+.008],1);alpha=.12*fade
        elif kind=='smoke':
            r=(.065+.30*u)*self.rad;z=2.65*u*self.speed; x=r*np.cos(th)+.36*u*u+.23*np.sin(12*u+4*t)*u;y=r*np.sin(th)+.16*np.cos(9*u+3*t)*u;size=.045+.09*u; rgb=np.tile([.56,.61,.69],(self.n,1));alpha=.040*fade
        else:raise ValueError('unknown effect')
        return ParticleState(np.column_stack([x,y,z]),size,np.uint8(np.clip(np.column_stack([rgb,alpha])*255,0,255)))

def nebula(n,seed=27,t=0.):
    r=np.random.default_rng(seed);a=r.uniform(0,2*np.pi,n);rr=r.random(n)**.65; arm=r.integers(0,3,n)*2*np.pi/3;a=arm+5*rr+.48*r.normal(size=n)+t;z=.18*r.normal(size=n)*(1-.6*rr); x=2.2*rr*np.cos(a);y=1.25*rr*np.sin(a);c=np.clip(rr+.2*r.normal(size=n),0,1);rgb=np.column_stack([.28+.62*(1-c),.30+.35*c,.72+.28*c]);alpha=.10+.12*(1-rr);return ParticleState(np.column_stack([x,y,z]),.035+.065*(1-rr),np.uint8(np.column_stack([rgb,alpha])*255))
