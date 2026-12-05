"""Bounded, trusted-SDK artistic effects; no physical fluid or optical solver."""
from dataclasses import dataclass
from numbers import Real
import hashlib, math
import numpy as np
from ..render import RenderOptions, PreviewResult, RenderError, _options, _LOCK
from ..render.backend import create_window, verify_window

class EffectError(ValueError): pass
MAX_PARTICLES=100_000
MAX_VOXELS=5_000_000

@dataclass(frozen=True, slots=True)
class ParticleSample:
    xyz: np.ndarray
    radius: np.ndarray
    rgba: np.ndarray

@dataclass(frozen=True, slots=True)
class VolumeSample:
    rgba: np.ndarray
    bounds: tuple

@dataclass(frozen=True, slots=True)
class DensitySample:
    density: np.ndarray
    bounds: tuple


def _real(x,lo,hi,name):
    if isinstance(x,(bool,np.bool_)) or not isinstance(x,Real) or not lo<=x<=hi: raise EffectError(f'invalid {name}')
    return float(x)

def _seed(x):
    if type(x) is not int or not 0<=x<=2**32-2: raise EffectError('seed must be integer in [0, 2**32-2]')
    return x

def _shape(shape):
    if not isinstance(shape,(tuple,list)) or len(shape)!=3 or any(type(x) is not int or not 2<=x<=256 for x in shape) or math.prod(shape)>MAX_VOXELS: raise EffectError('invalid voxel shape or budget')
    return tuple(shape)

def _bounds(bounds):
    if not isinstance(bounds,(tuple,list)) or len(bounds)!=3 or any(not isinstance(x,(tuple,list)) or len(x)!=2 for x in bounds): raise EffectError('expected three bound pairs')
    b=tuple(tuple(_real(x,-100,100,'bound') for x in pair) for pair in bounds)
    if any(not .01<=hi-lo<=100 for lo,hi in b): raise EffectError('invalid bound extent')
    return b

def _readonly(a):
    a=np.array(a,copy=True,order='C');a.setflags(write=False);return a

def _particle(sample):
    from .._inherited.particles import ParticleState
    if not isinstance(sample,ParticleSample): raise EffectError('expected ParticleSample')
    x,r,c=sample.xyz,sample.radius,sample.rgba
    if not all(isinstance(a,np.ndarray) for a in (x,r,c)) or x.ndim!=2 or x.shape[1]!=3 or not 1<=len(x)<=MAX_PARTICLES or r.shape!=(len(x),) or c.shape!=(len(x),4) or x.dtype.kind!='f' or r.dtype.kind!='f' or c.dtype!=np.uint8: raise EffectError('invalid particle arrays')
    if not np.isfinite(x).all() or not np.isfinite(r).all() or np.max(np.abs(x))>100 or np.any(r<1e-5) or np.any(r>10): raise EffectError('invalid particle values')
    return ParticleState(_readonly(x),_readonly(r),_readonly(c))

def sample_particles(kind, *, count=4000, seed=1, time=0.):
    """Seekable artistic particles in visual units; time is phase, not SI seconds."""
    from .._inherited import particles
    if not isinstance(kind,str) or kind not in ('flame','smoke','nebula'): raise EffectError('unknown particle effect')
    if type(count) is not int or not 1<=count<=MAX_PARTICLES: raise EffectError('invalid particle count')
    seed=_seed(seed);t=_real(time,-1000,1000,'phase')
    s=particles.nebula(count,seed,t) if kind=='nebula' else particles.Emitter(count,seed).sample(t,kind)
    result=ParticleSample(_readonly(s.xyz),_readonly(s.radius),_readonly(s.rgba));_particle(result);return result

def rasterize_particles(sample,bounds, *, shape=(64,64,64),sigma=1.25):
    from .._inherited.particle_volume import density_grid
    s=_particle(sample);b=_bounds(bounds);shape=_shape(shape);sigma=_real(sigma,.25,8,'sigma')
    grid=density_grid(s,b,shape,sigma)
    return DensitySample(_readonly(grid),b)

def sample_plume(*,phase=0.,shape=(64,48,96),lit=True):
    from .._inherited.plume import PlumeField,BOUNDS
    phase=_real(phase,-1000,1000,'phase');shape=_shape(shape)
    if type(lit) is not bool: raise EffectError('lit must be boolean')
    coords=_coordinates(shape,BOUNDS)
    return VolumeSample(_readonly(PlumeField(coords).rgba(phase,lit)),BOUNDS)

def _coordinates(shape,bounds):
    return np.meshgrid(*[np.linspace(a+(b-a)/(2*n),b-(b-a)/(2*n),n,dtype=np.float32) for (a,b),n in zip(bounds,shape)],indexing='ij',sparse=True)

def sample_nebula_volume(*,seed=808,dust_strength=1.):
    from .._inherited import nebula
    seed=_seed(seed);dust=_real(dust_strength,0,1,'dust strength');_shape(nebula.SHAPE)
    rgba,*_=nebula.build_field(_coordinates(nebula.SHAPE,nebula.BOUNDS),seed,dust)
    return VolumeSample(_readonly(rgba),nebula.BOUNDS)

def _volume(sample):
    if not isinstance(sample,VolumeSample) or not isinstance(sample.rgba,np.ndarray) or sample.rgba.ndim!=4 or sample.rgba.shape[-1]!=4 or sample.rgba.dtype!=np.uint8: raise EffectError('expected xyz RGBA uint8')
    return _shape(sample.rgba.shape[:3]),_bounds(sample.bounds),_readonly(sample.rgba)

def _density(sample):
    if not isinstance(sample,DensitySample) or not isinstance(sample.density,np.ndarray) or sample.density.dtype.kind!='f': raise EffectError('expected floating density array')
    _shape(sample.density.shape);b=_bounds(sample.bounds)
    if not np.isfinite(sample.density).all() or np.any(sample.density<0) or np.max(sample.density)>MAX_PARTICLES: raise EffectError('invalid density')
    return _readonly(sample.density.astype(np.float32)),b

def render_effect(sample, options=RenderOptions(), *, opacity_scale=.95, fixed_alpha_max=None, reference_density=1., emissive=False):
    """Static artistic effect preview, same explicit native backend and lock as geometry previews."""
    bg,d,u=_options(options)
    opacity=_real(opacity_scale,.01,1,'opacity scale')
    ref=_real(reference_density,1e-6,MAX_PARTICLES,'reference density')
    if type(emissive) is not bool: raise EffectError('emissive must be boolean')
    if options.light_intensity!=1.: raise EffectError('light intensity is not configurable for W04 effects')
    if not isinstance(sample,VolumeSample) and opacity!=.95: raise EffectError('opacity scale applies only to RGBA volumes')
    if not isinstance(sample,DensitySample) and ref!=1.: raise EffectError('reference density applies only to particle density volumes')
    if emissive and not isinstance(sample,ParticleSample): raise EffectError('emissive applies only to particle sprites')
    if fixed_alpha_max is not None and (type(fixed_alpha_max) is not int or not 1<=fixed_alpha_max<=255 or not isinstance(sample,VolumeSample)): raise EffectError('invalid fixed alpha maximum')
    if isinstance(sample,ParticleSample):
        prepared=_particle(sample);lo=(prepared.xyz-prepared.radius[:,None]*3).min(axis=0);hi=(prepared.xyz+prepared.radius[:,None]*3).max(axis=0)
    elif isinstance(sample,VolumeSample):
        shape,b,rgba=_volume(sample);lo=np.array(b)[:,0];hi=np.array(b)[:,1]
        if fixed_alpha_max is not None and (rgba[...,3].max()>fixed_alpha_max or (shape[0]+3)*shape[1]*shape[2]>MAX_VOXELS): raise EffectError('fixed range alpha or padded voxel budget exceeded')
    elif isinstance(sample,DensitySample):
        grid,b=_density(sample);lo=np.array(b)[:,0];hi=np.array(b)[:,1]
    else: raise EffectError('unsupported effect sample')
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    from .._inherited.particles import GaussianCloud
    from .._inherited.emission_volume import EmissionVolume
    from .._inherited.fixed_range_volume import FixedRangeVolume
    from .._inherited.particle_volume import volume_actor
    with _LOCK:
        win,expected=create_window(options.backend);r=vtk.vtkRenderer()
        try:
            win.SetOffScreenRendering(1);win.SetSize(options.width,options.height);win.SetMultiSamples(0);win.AddRenderer(r);r.SetBackground(*bg)
            if isinstance(sample,ParticleSample):
                owner=GaussianCloud(len(prepared.xyz),emissive);owner.update(prepared);r.AddActor(owner.actor)
            elif isinstance(sample,VolumeSample):
                owner=EmissionVolume(shape,b,opacity) if fixed_alpha_max is None else FixedRangeVolume(shape,b,opacity,fixed_alpha_max)
                owner.update(rgba);r.AddVolume(owner.actor)
            else:
                owner=volume_actor(grid,b,ref);r.AddVolume(owner)
            center=(hi+lo)/2;radius=float(np.linalg.norm(hi-lo)/2);aspect=options.width/options.height
            cam=r.GetActiveCamera();cam.SetFocalPoint(*center);cam.SetViewUp(*u);cam.SetViewAngle(35)
            if options.camera.projection=='orthographic':
                cam.ParallelProjectionOn();cam.SetParallelScale(1.12*radius/min(aspect,1));dist=4*radius
            else:
                cam.ParallelProjectionOff();dist=1.12*radius/math.sin(math.atan(math.tan(math.radians(17.5))*min(aspect,1)))
            cam.SetPosition(*(center+d*dist));r.ResetCameraClippingRange();win.Render();verify_window(win,expected)
            cap=vtk.vtkWindowToImageFilter();cap.SetInput(win);cap.SetInputBufferTypeToRGB();cap.ReadFrontBufferOff();cap.ShouldRerenderOff();cap.Update()
            image=cap.GetOutput();scalars=image.GetPointData().GetScalars()
            if image.GetDimensions()!=(options.width,options.height,1) or scalars is None or scalars.GetNumberOfComponents()!=3: raise RenderError('unexpected capture format')
            rgb=_readonly(vtk_to_numpy(scalars).reshape(options.height,options.width,3)[::-1])
            if np.all(rgb==rgb[0,0]): raise RenderError('uniform effect render')
            return PreviewResult(rgb,hashlib.sha256(rgb.tobytes()).hexdigest(),win.GetClassName(),vtk.vtkVersion.GetVTKVersion(),win.ReportCapabilities())
        finally:
            r.RemoveAllViewProps();win.Finalize()
