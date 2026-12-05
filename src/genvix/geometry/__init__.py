"""Bounded, renderer-independent primitive meshes and trusted VTK bending."""
from dataclasses import dataclass
from decimal import Decimal
from numbers import Real
from collections.abc import Mapping
import numpy as np
from ..core.validation import _load_validated_scene

RADIAL_SEGMENTS = 32
LATITUDE_SEGMENTS = 16
MAX_SCENE_VERTICES = 1_000_000
MAX_SCENE_TRIANGLES = 2_000_000
MAX_BEND_STRAIN = 1_000.0
MAX_BEND_CURVATURE = 1_000_000.0
MAX_BEND_ANGLE = 10_000.0

@dataclass(frozen=True, slots=True)
class Mesh:
    """Local SI mesh, float64 (n,3) vertices and int64 (m,3) triangle indices."""
    vertices: np.ndarray
    triangles: np.ndarray

    @property
    def bounds(self):
        return tuple((float(lo), float(hi)) for lo, hi in zip(self.vertices.min(axis=0), self.vertices.max(axis=0)))

class GeometryError(ValueError):
    pass


def _dimension(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Real, Decimal)):
        raise GeometryError('dimension must be a real number')
    try:
        x = float(value)
    except (ValueError, OverflowError) as exc:
        raise GeometryError('dimension outside supported range') from exc
    if not np.isfinite(x) or not 1e-12 <= x <= 1e6:
        raise GeometryError('dimension outside [1e-12, 1e6] metres')
    return x


def _mesh(vertices, triangles):
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(triangles, dtype=np.int64)
    v.setflags(write=False)
    f.setflags(write=False)
    return Mesh(v, f)


def build_primitive(spec: Mapping) -> Mesh:
    """Build centered closed triangles with outward winding; cylinders use +Z axis."""
    if not isinstance(spec, Mapping) or not isinstance(spec.get('type'), str):
        raise GeometryError('geometry must be a supported mapping')
    kind = spec['type']
    fields = {'box': {'width', 'height', 'depth'}, 'sphere': {'radius'}, 'cylinder': {'radius','height'}}.get(kind)
    if fields is None or set(spec) != fields | {'type'}:
        raise GeometryError('unsupported primitive or fields')
    dims = {k: _dimension(spec[k]) for k in fields}
    if kind == 'box':
        x,y,z = (dims[k]/2 for k in ('width','height','depth'))
        v = [(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),(-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]
        f = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
        return _mesh(v,f)
    n = RADIAL_SEGMENTS
    theta = np.arange(n)*2*np.pi/n
    circle = np.column_stack([np.cos(theta),np.sin(theta)])*dims['radius']
    if kind == 'cylinder':
        z = dims['height']/2
        v = np.concatenate([np.column_stack([circle,np.full(n,-z)]),np.column_stack([circle,np.full(n,z)]),[[0,0,-z],[0,0,z]]])
        f=[]
        for j in range(n):
            k=(j+1)%n
            f.extend([(j,k,n+k),(j,n+k,n+j),(2*n,k,j),(2*n+1,n+j,n+k)])
        return _mesh(v,f)
    r = dims['radius']; m = LATITUDE_SEGMENTS
    # South to north rings, with one vertex at each pole.
    v = [[0.,0.,-r]]
    for i in range(1,m):
        phi=-np.pi/2+i*np.pi/m
        v.extend(np.column_stack([circle*np.cos(phi),np.full(n,r*np.sin(phi))]))
    v.append([0.,0.,r]); f=[]; north=len(v)-1
    for j in range(n):
        k=(j+1)%n
        f.append((0,1+k,1+j))
        for i in range(m-2):
            a=1+i*n; b=a+n
            f.extend([(a+j,a+k,b+k),(a+j,b+k,b+j)])
        a=1+(m-2)*n
        f.append((north,a+j,a+k))
    return _mesh(v,f)


def compile_geometry(scene_path) -> dict[str, Mesh]:
    """Read/validate exactly one scene snapshot, then build its local primitive meshes.

    No render, numerical execution, asset reading or output writes.
    """
    result, doc = _load_validated_scene(scene_path)
    if not result.valid:
        raise GeometryError('invalid scene: '+', '.join(d.code for d in result.diagnostics[:8]))
    sizes={'box':(8,12),'cylinder':(2*RADIAL_SEGMENTS+2,4*RADIAL_SEGMENTS),'sphere':(2+(LATITUDE_SEGMENTS-1)*RADIAL_SEGMENTS,2*(LATITUDE_SEGMENTS-1)*RADIAL_SEGMENTS)}
    totals=[0,0]
    for obj in doc['objects']:
        n,f=sizes[obj['geometry']['type']];totals[0]+=n;totals[1]+=f
    if totals[0]>MAX_SCENE_VERTICES or totals[1]>MAX_SCENE_TRIANGLES:
        raise GeometryError('scene exceeds geometry budget')
    return {obj['id']: build_primitive(obj['geometry']) for obj in doc['objects']}


def bend_mesh(mesh, strain, curvature):
    """Return a bent deep copy of trusted vtkPolyData; never mutate caller mesh.

    Requires float32/float64 points, normals, tangents. Geometry mapping only.
    """
    from vtkmodules.vtkCommonDataModel import vtkPolyData
    from vtk.util.numpy_support import vtk_to_numpy
    from .._inherited.deformation import PlanarBendMesh
    if not isinstance(mesh, vtkPolyData) or not 1 <= mesh.GetNumberOfPoints() <= MAX_SCENE_VERTICES or mesh.GetNumberOfCells() > MAX_SCENE_TRIANGLES:
        raise GeometryError('expected bounded nonempty vtkPolyData')
    if not all(isinstance(x, Real) and not isinstance(x,(bool,np.bool_)) for x in (strain,curvature)):
        raise GeometryError('bend parameters must be real')
    try:
        strain,curvature=float(strain),float(curvature)
    except (ValueError,OverflowError) as exc:
        raise GeometryError('invalid bend parameters') from exc
    if not np.isfinite([strain,curvature]).all() or not -1 < strain <= MAX_BEND_STRAIN or abs(curvature) > MAX_BEND_CURVATURE:
        raise GeometryError('invalid bend parameters')
    pd=mesh.GetPointData()
    for arr in (mesh.GetPoints().GetData(),pd.GetNormals(),pd.GetTangents()):
        if arr is None:
            raise GeometryError('points, normals and tangents required')
        a=vtk_to_numpy(arr)
        if a.shape != (mesh.GetNumberOfPoints(),3) or a.dtype not in (np.float32,np.float64) or not np.isfinite(a).all():
            raise GeometryError('invalid points, normals or tangents')
    points=vtk_to_numpy(mesh.GetPoints().GetData()).astype(np.float64,copy=False)
    with np.errstate(over='ignore',invalid='ignore'):
        stretched=points[:,2]*(1+strain)
        angle=curvature*stretched
    if not np.isfinite(stretched).all() or not np.isfinite(angle).all() or np.max(np.abs(angle))>MAX_BEND_ANGLE:
        raise GeometryError('bend exceeds numerical angle or coordinate bounds')
    result=vtkPolyData();result.DeepCopy(mesh)
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            model=PlanarBendMesh(result);model.update(strain,curvature)
            if not all(np.isfinite(a).all() for a in (model.points,model.normals,model.tangents)):
                raise GeometryError('nonfinite bend output')
    except (FloatingPointError,ValueError) as exc:
        raise GeometryError('invalid planar bend: '+str(exc)) from exc
    return result
