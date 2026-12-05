"""PMGateAI surface-detail extension. Display geometry only; no collision changes.
All textures are original, seeded, periodic procedural assets in UV space.
"""
from dataclasses import dataclass
import numpy as np
import vtk
from scipy.ndimage import gaussian_filter
from vtk.util.numpy_support import numpy_to_vtk

@dataclass(frozen=True)
class BeveledMesh:
    solid: vtk.vtkPolyData
    display: vtk.vtkPolyData


def _poly(points, triangles, normals=None, uv=None, tangents=None):
    p=vtk.vtkPoints(); p.SetData(numpy_to_vtk(np.asarray(points,dtype=np.float64),deep=True))
    c=vtk.vtkCellArray()
    for ids in triangles:
        c.InsertNextCell(3)
        for i in ids: c.InsertCellPoint(int(i))
    m=vtk.vtkPolyData(); m.SetPoints(p); m.SetPolys(c)
    for values,name,setter in [(normals,'Normals','SetNormals'),(uv,'UV','SetTCoords'),(tangents,'Tangents','SetTangents')]:
        if values is not None:
            a=numpy_to_vtk(np.asarray(values,dtype=np.float32),deep=True); a.SetName(name); getattr(m.GetPointData(),setter)(a)
    return m


def rounded_box(dimensions, radius, segments=6, center=(0,0,0)):
    """Rounded rectangular solid and UV-split render mesh; exact outer dimensions.
    Radius strictly inside smallest half-extent. Each face owns a UV island.
    Canonical solid is welded, whereas display vertices duplicate at UV seams.
    """
    d=np.asarray(dimensions,float); origin=np.asarray(center,float)
    if d.shape!=(3,) or origin.shape!=(3,) or not np.isfinite(d).all() or not np.isfinite(origin).all() or not np.isfinite(radius) or not 0<radius<min(d)/2 or not isinstance(segments,int) or not 2<=segments<=64:
        raise ValueError('invalid rounded box parameters')
    h=d/2; inner=h-radius
    coords=[np.r_[np.linspace(-v,-v+radius,segments+1),np.linspace(v-radius,v,segments+1)] for v in h]
    count=len(coords[0]); vertices={}; sp=[]; st=[]; dp=[]; dt=[]; dn=[]; du=[]; dg=[]
    def evaluate(q):
        a=np.clip(q,-inner,inner); v=q-a; n=v/np.linalg.norm(v); return a+radius*n+origin,n
    for axis in range(3):
        for sign in (-1,1):
            u=(axis+1)%3; v=(axis+2)%3
            if sign<0: u,v=v,u
            offset=len(dp); face_ids=[]
            for j in range(count):
                for i in range(count):
                    k=[0,0,0]; k[axis]=0 if sign<0 else count-1; k[u]=i; k[v]=j
                    q=np.array([coords[a][k[a]] for a in range(3)]); p,n=evaluate(q)
                    key=tuple(k)
                    if key not in vertices: vertices[key]=len(sp); sp.append(p)
                    face_ids.append(vertices[key]); dp.append(p); dn.append(n); du.append(((q[u]+h[u])/d[u],(q[v]+h[v])/d[v]))
                    # Positive-U derivative of the rounded-box projection (finite difference), orthogonalized.
                    step=np.zeros(3); step[u]=radius*1e-5
                    t=evaluate(q+step)[0]-evaluate(q-step)[0]; t-=n*np.dot(t,n); t/=np.linalg.norm(t); dg.append(t)
            for j in range(count-1):
                for i in range(count-1):
                    a=j*count+i; b=a+1; c=a+count+1; e=a+count
                    for tri in ((a,b,c),(a,c,e)):
                        dt.append(tuple(offset+x for x in tri)); st.append(tuple(face_ids[x] for x in tri))
    return BeveledMesh(_poly(sp,st),_poly(dp,dt,dn,du,dg))


@dataclass(frozen=True)
class SurfaceMaps:
    albedo: np.ndarray
    normal: np.ndarray
    orm: np.ndarray


def surface_maps(size=512, seed=921, style='brushed', strength=.55):
    """Generate linear scalar maps and sRGB base-color bytes. ORM=AO, roughness, metalness.
    Height derivatives use wrapped differences; repeat texture, not duplicated endpoint texels.
    """
    if not isinstance(size,int) or not 64<=size<=2048 or style not in ('brushed','cast','painted') or not np.isfinite(strength) or not 0<=strength<=1:
        raise ValueError('invalid surface map parameters')
    rng=np.random.default_rng(seed); raw=rng.normal(size=(size,size)); scale=size/512
    def filtered(a,s):
        f=gaussian_filter(a,tuple(max(.45,x*scale) for x in s),mode='wrap'); return np.clip(f/max(f.std(),1e-10),-3,3)/3
    grain=filtered(raw,(.9,15) if style=='brushed' else (1.4,1.4)); broad=filtered(rng.normal(size=(size,size)),(22,22)); fine=filtered(rng.normal(size=(size,size)),(.6,.6))
    if style=='brushed': base=np.array([.76,.79,.82]); rough=.34; metal=1.; height=.75*grain+.15*fine+.10*broad
    elif style=='cast': base=np.array([.59,.62,.65]); rough=.56; metal=1.; height=.7*grain+.3*fine
    else: base=np.array([.15,.30,.39]); rough=.45; metal=0.; height=.45*grain+.55*fine
    # Broad variation modulates color; directional grain modulates roughness; no fabricated AO.
    variation=1+strength*(.07*broad+.04*grain)
    albedo=np.broadcast_to(base,(size,size,3))*variation[...,None]
    r=np.clip(rough+strength*(.12*grain+.06*broad),.08,.95)
    dx=(np.roll(height,-1,1)-np.roll(height,1,1))*.5; dy=(np.roll(height,-1,0)-np.roll(height,1,0))*.5
    norm=np.stack((-dx*strength*2.4,-dy*strength*2.4,np.ones_like(dx)),-1); norm/=np.linalg.norm(norm,axis=-1,keepdims=True)
    orm=np.stack((np.ones_like(r),r,np.full_like(r,metal)),-1)
    quant=lambda a: np.uint8(np.clip(np.round(a*255),0,255))
    return SurfaceMaps(quant(albedo),quant(norm*.5+.5),quant(orm))


def texture(data, srgb=False):
    a=np.asarray(data)
    if a.ndim!=3 or a.shape[2]!=3 or a.dtype!=np.uint8: raise ValueError('expected RGB uint8 image')
    h,w,_=a.shape; im=vtk.vtkImageData(); im.SetDimensions(w,h,1); im.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(a.reshape(-1,3)),deep=True))
    t=vtk.vtkTexture(); t.SetInputData(im); t.SetColorModeToDirectScalars(); t.SetUseSRGBColorSpace(bool(srgb)); t.RepeatOn(); t.InterpolateOn(); t.MipmapOn(); return t


def apply_surface(actor, maps, normal_scale=.65):
    """Requires UV, normals, tangents; no silent fallback or source mutation."""
    if not np.isfinite(normal_scale) or not 0<=normal_scale<=2: raise ValueError('invalid normal scale')
    actor.GetMapper().Update(); pd=actor.GetMapper().GetInput().GetPointData()
    if any(a is None for a in (pd.GetTCoords(),pd.GetNormals(),pd.GetTangents())): raise ValueError('surface requires UV, normals and tangents')
    p=actor.GetProperty(); p.SetInterpolationToPBR(); p.SetColor(1,1,1); p.SetMetallic(1); p.SetRoughness(1); p.SetAnisotropy(0)
    p.SetBaseColorTexture(texture(maps.albedo,True)); p.SetNormalTexture(texture(maps.normal)); p.SetNormalScale(normal_scale); p.SetORMTexture(texture(maps.orm)); return actor
