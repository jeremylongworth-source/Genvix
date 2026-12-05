"""Local preview and rendering APIs with documented execution limits."""
from dataclasses import dataclass
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
import hashlib
import math
import threading
import numpy as np
from ..core.validation import _load_validated_scene
from .._workspace import output_directory, ProductionError
from ..geometry import build_primitive, Mesh, GeometryError

from .backend import RenderError, create_window, verify_window, select_backend

@dataclass(frozen=True, slots=True)
class ObjectStyle:
    translation: tuple = (0., 0., 0.)
    rotation_degrees: tuple = (0., 0., 0.)
    color: tuple = (.32, .65, .88)

@dataclass(frozen=True, slots=True)
class CameraView:
    direction: tuple = (3., -5., 3.)
    up: tuple = (0., 0., 1.)
    projection: str = 'orthographic'

@dataclass(frozen=True, slots=True)
class RenderOptions:
    width: int = 640
    height: int = 480
    background: tuple = (.035, .055, .085)
    camera: CameraView = CameraView()
    light_intensity: float = 1.
    backend: str = "auto"

@dataclass(frozen=True, slots=True)
class PreviewResult:
    rgb: np.ndarray
    pixel_sha256: str
    backend: str
    vtk_version: str
    renderer_info: str

_LOCK = threading.Lock()
MAX_OBJECTS = 128
MAX_PIXELS = 4_194_304

def _vec(value, name, lo, hi):
    if not isinstance(value, (tuple,list)) or len(value)!=3 or any(isinstance(x,(bool,np.bool_)) or not isinstance(x,Real) for x in value):
        raise RenderError(f'{name} must be three real values')
    try: a=np.asarray(value,dtype=np.float64)
    except (ValueError,OverflowError,TypeError) as e: raise RenderError(f'invalid {name}') from e
    if not np.isfinite(a).all() or np.any(a<lo) or np.any(a>hi): raise RenderError(f'{name} outside supported bounds')
    return a

def _options(o):
    if not isinstance(o,RenderOptions): raise RenderError('expected RenderOptions')
    if any(type(x) is not int or not 16<=x<=4096 for x in (o.width,o.height)) or o.width*o.height>MAX_PIXELS: raise RenderError('invalid preview dimensions or pixel budget')
    bg=_vec(o.background,'background',0,1)
    c=o.camera
    if not isinstance(c,CameraView) or c.projection not in ('orthographic','perspective'): raise RenderError('unsupported camera projection')
    d=_vec(c.direction,'camera direction',-1e6,1e6);u=_vec(c.up,'camera up',-1e6,1e6)
    if np.linalg.norm(d)<1e-9 or np.linalg.norm(u)<1e-9: raise RenderError('zero camera direction or up')
    d/=np.linalg.norm(d);u/=np.linalg.norm(u)
    if np.linalg.norm(np.cross(d,u))<1e-6: raise RenderError('camera up parallel to direction')
    u-=np.dot(u,d)*d;u/=np.linalg.norm(u)
    if isinstance(o.light_intensity,bool) or not isinstance(o.light_intensity,Real) or not .1<=o.light_intensity<=2: raise RenderError('light intensity outside [0.1,2]')
    return bg,d,u

def mesh_to_vtk(mesh: Mesh):
    """Deep-copy bounded triangles into vtkPolyData, preserving canonical topology."""
    if not isinstance(mesh,Mesh): raise RenderError('expected Mesh')
    v,f=mesh.vertices,mesh.triangles
    if not isinstance(v,np.ndarray) or not isinstance(f,np.ndarray) or v.dtype!=np.float64 or f.dtype!=np.int64 or v.ndim!=2 or f.ndim!=2 or v.shape[1]!=3 or f.shape[1]!=3 or not 3<=len(v)<=1_000_000 or not 1<=len(f)<=2_000_000: raise RenderError('invalid mesh arrays')
    if not np.isfinite(v).all() or np.max(np.abs(v))>1e6 or np.any(f<0) or np.any(f>=len(v)) or np.any(f[:,0]==f[:,1]) or np.any(f[:,0]==f[:,2]) or np.any(f[:,1]==f[:,2]): raise RenderError('invalid mesh values or triangle indices')
    if np.any(np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)==0): raise RenderError('degenerate triangle')
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray
    pts=vtk.vtkPoints();pts.SetData(numpy_to_vtk(np.ascontiguousarray(v),deep=True))
    cells=vtk.vtkCellArray();cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0,3*len(f)+1,3,dtype=np.int64),deep=True),numpy_to_vtkIdTypeArray(np.ascontiguousarray(f).ravel(),deep=True))
    pd=vtk.vtkPolyData();pd.SetPoints(pts);pd.SetPolys(cells);return pd

def _prepare(path, options, styles):
    bg,d,u=_options(options)
    result,doc=_load_validated_scene(path)
    if not result.valid: raise RenderError('invalid scene: '+', '.join(x.code for x in result.diagnostics[:8]))
    if len(doc['objects'])>MAX_OBJECTS: raise RenderError('preview object budget exceeded')
    ids={x['id'] for x in doc['objects']}
    if doc['schema_version']=='0.2':
        if styles is not None and (not isinstance(styles,Mapping) or styles):
            raise RenderError('schema 0.2 owns object styles; SDK style overrides are not supported')
        styles={a['target']:ObjectStyle(tuple(map(float,a['translation']['from'])),tuple(map(float,a['rotation_degrees']['from']))) for a in doc.get('animation',{}).get('tracks',[])}
    if styles is None: styles={}
    if not isinstance(styles,Mapping) or any(k not in ids for k in styles): raise RenderError('unknown object style identifier')
    meshes=[]
    for obj in doc['objects']:
        s=styles.get(obj['id'],ObjectStyle())
        if not isinstance(s,ObjectStyle): raise RenderError('expected ObjectStyle')
        tr=_vec(s.translation,'translation',-1e6,1e6);rot=_vec(s.rotation_degrees,'rotation',-36000,36000);color=_vec(s.color,'color',0,1)
        try: m=build_primitive(obj['geometry'])
        except GeometryError as e: raise RenderError(str(e)) from e
        if min(hi-lo for lo,hi in m.bounds)<1e-6: raise RenderError('preview minimum primitive dimension is 1e-6 m')
        meshes.append((m,tr,rot,color))
    return doc,meshes,bg,d,u

def _render(prepared,o,*,framing=None,effects=()):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    from .._inherited.studio import display_mesh
    _,meshes,bg,d,u=prepared
    with _LOCK:
        win,expected=create_window(o.backend);r=vtk.vtkRenderer()
        try:
            win.SetOffScreenRendering(1);win.SetSize(o.width,o.height);win.SetMultiSamples(0);win.AddRenderer(r)
            r.SetBackground(*bg);r.AutomaticLightCreationOff()
            bounds=[]
            for mesh,tr,rot,color in meshes:
                mapper=vtk.vtkPolyDataMapper();mapper.SetInputData(display_mesh(mesh_to_vtk(mesh)));mapper.ScalarVisibilityOff()
                actor=vtk.vtkActor();actor.SetMapper(mapper)
                if len(rot)==4:
                    from ..runtime.playback import quaternion_matrix
                    matrix=vtk.vtkMatrix4x4();rotation=quaternion_matrix(rot)
                    for a in range(3):
                        for b in range(3): matrix.SetElement(a,b,float(rotation[a,b]))
                        matrix.SetElement(a,3,float(tr[a]))
                    actor.SetUserMatrix(matrix)
                else:
                    actor.SetPosition(*tr);actor.SetOrientation(*rot)
                p=actor.GetProperty();p.SetInterpolationToPhong();p.SetColor(*color);p.SetAmbient(.18);p.SetDiffuse(.72);p.SetSpecular(.25);p.SetSpecularPower(24)
                r.AddActor(actor);bounds.append(np.asarray(actor.GetBounds()).reshape(3,2))
            if effects:
                from ..effects.composition import add_effect_actors
                effect_owners=add_effect_actors(r,effects)
                bounds.extend(np.column_stack((s.lo,s.hi)) for s,_ in effects)
            b=np.asarray(bounds);lo=b[:,:,0].min(axis=0);hi=b[:,:,1].max(axis=0);center=(hi+lo)/2;radius=float(np.linalg.norm(hi-lo)/2)
            if framing is not None: center,radius=framing
            if not 1e-6<=radius<=3e6: raise RenderError('preview scene extent outside supported range')
            aspect=o.width/o.height; cam=r.GetActiveCamera();cam.SetFocalPoint(*center);cam.SetViewUp(*u);cam.SetViewAngle(35)
            if o.camera.projection=='orthographic':
                cam.ParallelProjectionOn();cam.SetParallelScale(1.15*radius/max(min(aspect,1),1e-9));distance=4*radius
            else:
                cam.ParallelProjectionOff();half=math.atan(math.tan(math.radians(17.5))*min(aspect,1));distance=1.15*radius/math.sin(half)
            cam.SetPosition(*(center+d*distance));r.ResetCameraClippingRange()
            right=np.cross(d,u)
            for offset,intensity in ((d+u+right,.85),(d-u-right,.35),(-d+u,.55)):
                light=vtk.vtkLight();light.SetLightTypeToSceneLight();light.SetPosition(*(center+offset*radius*3));light.SetFocalPoint(*center);light.SetIntensity(intensity*float(o.light_intensity));r.AddLight(light)
            win.Render();verify_window(win,expected)
            cap=vtk.vtkWindowToImageFilter();cap.SetInput(win);cap.SetInputBufferTypeToRGB();cap.ReadFrontBufferOff();cap.ShouldRerenderOff();cap.Update()
            image=cap.GetOutput();scalars=image.GetPointData().GetScalars()
            if image.GetDimensions()!=(o.width,o.height,1) or scalars is None or scalars.GetNumberOfComponents()!=3: raise RenderError('unexpected render capture format')
            rgb=np.ascontiguousarray(vtk_to_numpy(scalars).reshape(o.height,o.width,3)[::-1]);rgb.setflags(write=False)
            if np.all(rgb==rgb[0,0]): raise RenderError('uniform render; no visible geometry')
            return PreviewResult(rgb,hashlib.sha256(rgb.tobytes()).hexdigest(),win.GetClassName(),vtk.vtkVersion.GetVTKVersion(),win.ReportCapabilities())
        finally:
            r.RemoveAllViewProps();win.Finalize()

def render_preview(scene_path, options=RenderOptions(), *, styles=None):
    """Render a static scene to memory. No simulation, network, or output writes."""
    return _render(_prepare(scene_path,options,styles),options)

def save_preview(scene_path, options=RenderOptions(), *, styles=None):
    """Explicitly write one new preview.png in the scene's confined output directory.

    Trusted local workspace only; no adversarial filesystem race protection.
    """
    from PIL import Image
    prepared=_prepare(scene_path,options,styles);root=Path(scene_path).parent.resolve(strict=True);raw=prepared[0]['output']['directory']
    dest=root/raw/'preview.png'
    if dest.exists() or dest.is_symlink(): raise RenderError('preview already exists; refusing overwrite')
    result=_render(prepared,options)
    try:
        dest=output_directory(root,raw,create=True)/'preview.png'
    except (ProductionError,OSError) as exc:
        raise RenderError('unsafe output directory') from exc
    try:
        with dest.open('xb') as stream:
            Image.fromarray(result.rgb).save(stream,format='PNG')
    except FileExistsError as exc: raise RenderError('preview already exists; refusing overwrite') from exc
    return result,dest
