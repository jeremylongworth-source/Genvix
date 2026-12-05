"""Reusable VTK display engine; canonical geometry remains separate."""
from dataclasses import dataclass,asdict
import math
import numpy as np
import vtk
from .studio_base import Lab
from .studio_textures import softboxes
@dataclass(frozen=True)
class Material:
    rgb: tuple
    metallic: float
    roughness: float
    anisotropy: float=0.
    normal_scale: float=0.
MATERIALS={'steel':Material((.67,.71,.76),1,.34,.28,.16),'copper':Material((.92,.49,.26),1,.29,.24,.12),'brass':Material((.76,.57,.26),1,.32),'housing':Material((.035,.12,.18),.52,.35),'base':Material((.055,.073,.095),.20,.49),'floor':Material((.012,.016,.024),0,.82),'cyan':Material((.06,.78,.92),0,.4)}
PRESETS={'technical':dict(light_scale=.65,background=(.026,.038,.05),ao_radius=.20,ao_bias=.008,ao_samples=32),'midnight':dict(light_scale=.43,background=(.013,.022,.036),ao_radius=.23,ao_bias=.008,ao_samples=48)}
def apply_material(obj,key,normal=None):
    m=MATERIALS[key];p=obj.GetProperty();p.SetInterpolationToPBR();p.SetColor(*m.rgb);p.SetMetallic(m.metallic);p.SetRoughness(m.roughness)
    obj.GetMapper().Update();mesh=obj.GetMapper().GetInput();point=mesh.GetPointData() if mesh is not None else None
    supported=point is not None and point.GetTCoords() is not None and point.GetTangents() is not None and point.GetNormals() is not None
    p.SetAnisotropy(m.anisotropy if supported else 0)
    if supported and normal is not None and m.normal_scale>0:p.SetNormalTexture(normal);p.SetNormalScale(m.normal_scale)
    return obj

def studio(width,height,preset='midnight'):
    p=PRESETS[preset];lab=Lab(width,height);r=lab.r;lab.win.SetAlphaBitPlanes(1);lab.env=softboxes();r.SetEnvironmentTexture(lab.env,False);r.GradientBackgroundOff();r.SetBackground(*p['background']);lights=r.GetLights();lights.InitTraversal()
    for _ in range(lights.GetNumberOfItems()):
        light=lights.GetNextItem();light.SetIntensity(light.GetIntensity()*p['light_scale'])
    r.SetUseSSAO(True);r.SetSSAORadius(p['ao_radius']);r.SetSSAOBias(p['ao_bias']);r.SetSSAOKernelSize(p['ao_samples']);r.SSAOBlurOn();return lab

def sector_mesh(start,end,inner,outer,gap,center=135.,z=0.,segments=160):
    """Closed annular solid along X; gap=0 has periodic topology, no end seam."""
    if not (end>start and 0<inner<outer and 0<=gap<360 and segments>=8):raise ValueError('invalid sector')
    closed=gap==0;n=segments if closed else segments+1;pts=vtk.vtkPoints();cells=vtk.vtkCellArray();a0=center+gap/2
    for i in range(n):
        t=math.radians(a0+(360-gap)*i/segments)
        for x,r in [(start,inner),(start,outer),(end,outer),(end,inner)]:pts.InsertNextPoint(x,r*math.cos(t),z+r*math.sin(t))
    def face(ids):
        cells.InsertNextCell(len(ids))
        for j in ids:cells.InsertCellPoint(j)
    for i in range(segments):
        j=(i+1)%n
        for k in range(4):q=(k+1)%4;face([4*i+k,4*j+k,4*j+q,4*i+q])
    if not closed:face([3,2,1,0]);face([4*(n-1)+j for j in range(4)])
    pd=vtk.vtkPolyData();pd.SetPoints(pts);pd.SetPolys(cells);return pd

def display_mesh(pd):
    f=vtk.vtkPolyDataNormals();f.SetInputData(pd);f.ConsistencyOn();f.AutoOrientNormalsOn();f.SplittingOn();f.SetFeatureAngle(40);f.Update();return f.GetOutput()

def manifold_edges(pd):
    e=vtk.vtkFeatureEdges();e.SetInputData(pd);e.BoundaryEdgesOn();e.NonManifoldEdgesOn();e.FeatureEdgesOff();e.ManifoldEdgesOff();e.Update();return e.GetOutput().GetNumberOfCells()

def aabb_gap(a,b):
    """VTK bounds. Zero is inconclusive, not collision."""
    if any(len(v)!=6 or not all(math.isfinite(x) for x in v) or any(v[i]>v[i+1] for i in (0,2,4)) for v in (a,b)):raise ValueError('invalid bounds')
    return math.sqrt(sum(max(0,a[i]-b[i+1],b[i]-a[i+1])**2 for i in (0,2,4)))

def vector_transform(origin,vector,scale=1.):
    v=np.asarray(vector,float);mag=float(np.linalg.norm(v))
    if v.shape!=(3,) or not np.isfinite(v).all() or not math.isfinite(scale) or scale<=0:raise ValueError('invalid vector')
    if mag<1e-9:return None
    u=v/mag;axis=np.cross([1,0,0],u);tr=vtk.vtkTransform();tr.Translate(*origin)
    if np.linalg.norm(axis)>1e-10:tr.RotateWXYZ(math.degrees(math.acos(np.clip(u[0],-1,1))),*axis)
    elif u[0]<0:tr.RotateZ(180)
    tr.Scale(mag*scale,.52,.52);return tr

def reveal(phase):
    p=phase%1.;s=max(0.,min(1.,(p-.08)/.19,(.92-p)/.19));return 150*s*s*(3-2*s)

def registry():
    return {'schema':1,'materials':{k:asdict(v) for k,v in MATERIALS.items()},'lighting':PRESETS,'provenance':'Original procedural recipes; artistic parameters, not measured constants.','qualification':'fixture-tested where documented; owner approval pending'}
