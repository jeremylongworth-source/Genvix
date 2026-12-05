"""Contact-model APIs with documented engineering and precision limits."""
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from math import isfinite
from numbers import Real
import numpy as np

class PhysicsError(ValueError):
    """Rejected or numerically failed bounded physics request."""

PRECISION_NOTICE = ('PHY-004: 40.02 mm and 40.2 mm spheres falsely passed a nominal '
                    '40 mm aperture in historical compliant-contact fixtures. '
                    'No rigid exclusion, precision sizing, CCD or calibrated screening efficiency guarantee.')
_MODELS = ('soft_disc_2d', 'soft_sphere_3d', 'fixed_cylinder_3d', 'moving_cylinder_3d')


def physics_models():
    return _MODELS


def model_qualification(model):
    if type(model) is not str or model not in _MODELS:
        raise PhysicsError('unknown contact model')
    return {'model':model, 'status':'development demonstration; not application validated',
            'units': 'SI-like illustrative lengths and seconds; normalized mass' if model == _MODELS[0] else 'SI (m, s, kg, rad)',
            'precision_aperture_qualified': False, 'engineering_use_qualified': False,
            'limitations': [PRECISION_NOTICE, 'soft compliant contact; no continuous collision detection',
                            'no calibrated industrial throughput or safety-critical analysis',
                            'no angular degrees of freedom in disc model' if model == _MODELS[0] else 'spheres only; no static friction history or coupled boundary dynamics']}

@dataclass(frozen=True, slots=True)
class ContactParameters:
    stiffness: float = 20000.
    damping_ratio: float = .18
    tangent_damping: float = 1.
    friction: float = .45

@dataclass(frozen=True, slots=True)
class FixedCylinder:
    center: tuple
    axis: tuple
    half_length: float
    radius: float

@dataclass(frozen=True, slots=True)
class PrescribedCylinder:
    cylinder: FixedCylinder
    drift: tuple = (0.,0.,0.)
    amplitude: tuple = (0.,0.,0.)
    frequency: float = 0.
    phase: float = 0.
    angular_velocity: tuple = (0.,0.,0.)

@dataclass(frozen=True, slots=True)
class PhysicsResult:
    model: str
    sample_interval: Fraction
    substeps: int
    endpoint_included: bool
    states: MappingProxyType
    diagnostics: MappingProxyType

    def sample_time(self,index):
        if type(index) is not int or not 0 <= index < len(self.states['positions']):
            raise IndexError('sample index outside result')
        return self.sample_interval*index

    def qualification(self):
        return model_qualification(self.model)


def _scalar(x,lo,hi,name):
    if isinstance(x,(bool,np.bool_)) or not isinstance(x,Real) or not isfinite(x) or not lo<=x<=hi:
        raise PhysicsError(f'{name} outside supported bounds [{lo}, {hi}]')
    return float(x)


def _array(x,shape,limit,name):
    try: a=np.asarray(x)
    except (TypeError,ValueError,OverflowError) as e: raise PhysicsError(f'invalid {name}') from e
    if a.shape!=shape or a.dtype.kind not in 'iuf': raise PhysicsError(f'invalid {name} shape or dtype')
    a=np.array(a,dtype=np.float64,order='C',copy=True)
    if not np.isfinite(a).all() or np.any(np.abs(a)>limit): raise PhysicsError(f'invalid {name} magnitude')
    return a


def _sequence(x,maximum,name):
    if not isinstance(x,(tuple,list)) or len(x)>maximum: raise PhysicsError(f'invalid {name} sequence or count')
    return x


def _timing(intervals,fps,substeps):
    for x,lo,hi,name in ((intervals,1,3600,'intervals'),(fps,1,240,'fps'),(substeps,1,20000,'substeps')):
        if type(x) is not int or not lo<=x<=hi: raise PhysicsError(f'invalid {name}')
    steps=intervals*substeps
    if steps>250_000 or Fraction(intervals,fps)>60: raise PhysicsError('time budget exceeded')
    return steps,1/(fps*substeps),intervals/fps


def _purpose(purpose):
    if type(purpose) is not str or purpose!='demonstration':
        raise PhysicsError('only demonstration use is supported; '+PRECISION_NOTICE)


def _finish(model, fps, substeps, endpoint, data, diagnostics):
    for k,v in data.items():
        if not np.isfinite(v).all(): raise PhysicsError(f'nonfinite output: {k}')
        v.setflags(write=False)
    for k,v in diagnostics.items():
        if isinstance(v,(float,int)) and not isfinite(v): raise PhysicsError(f'nonfinite diagnostic: {k}')
    diagnostics.update({'precision_aperture_qualified':False,'engineering_use_qualified':False,
                        'qualification_notice':PRECISION_NOTICE})
    return PhysicsResult(model,Fraction(1,fps),substeps,endpoint,MappingProxyType(data),MappingProxyType(diagnostics))


def simulate_spheres(positions,radii,*, model='soft_sphere_3d', velocities=None,
                     angular_velocities=None, orientations=None, density=2500., planes=(),
                     cylinders=(), gravity=(0,0,-9.81), contact=ContactParameters(),
                     intervals=30, fps=30, substeps=400, purpose='demonstration'):
    """Run a bounded 3D compliant sphere model; samples include both endpoints.

    `intervals` is a physical sample interval count, not a video frame count.
    The returned sample times are exact rational seconds. No precision screening
    or engineering mode is available. Trusted in-memory inputs only.
    """
    _purpose(purpose)
    if type(model) is not str or model not in _MODELS[1:]: raise PhysicsError('unknown sphere model')
    steps,dt,duration=_timing(intervals,fps,substeps)
    try: n=len(radii)
    except TypeError as e: raise PhysicsError('invalid radii') from e
    if not 1<=n<=128: raise PhysicsError('sphere count outside [1,128]')
    r=_array(radii,(n,),1.,'radii')
    if np.any(r<.001): raise PhysicsError('minimum sphere radius is 1 mm')
    p=_array(positions,(n,3),100.,'positions')
    v=None if velocities is None else _array(velocities,(n,3),100.,'velocities')
    w=None if angular_velocities is None else _array(angular_velocities,(n,3),10000.,'angular velocities')
    q=None if orientations is None else _array(orientations,(n,4),1.,'orientations')
    if q is not None and np.any(np.abs(np.linalg.norm(q,axis=1)-1)>1e-8): raise PhysicsError('unit scalar-first quaternions required')
    for i in range(n):
        if np.any(np.linalg.norm(p[i+1:]-p[i],axis=1)<1e-12): raise PhysicsError('coincident centers')
    d=_scalar(density,1,30000,'density')
    g=_array(gravity,(3,),100.,'gravity')
    if type(contact) is not ContactParameters: raise PhysicsError('expected ContactParameters')
    k=_scalar(contact.stiffness,1,1e8,'stiffness');z=_scalar(contact.damping_ratio,0,2,'damping ratio')
    ct=_scalar(contact.tangent_damping,0,1e4,'tangent damping');mu=_scalar(contact.friction,0,2,'friction')
    mass=4*np.pi/3*r**3*d
    if dt*np.sqrt(2*k/mass.min())>.12: raise PhysicsError('timestep exceeds normal spring stability guard')
    if 2*z*dt*np.sqrt(k/mass.min())>.2 or 7*ct*dt/mass.min()>.2: raise PhysicsError('timestep exceeds conservative damping guard')
    pl=[]
    for plane in _sequence(planes,32,'planes'):
        if not isinstance(plane,(list,tuple)) or len(plane)!=2: raise PhysicsError('plane requires normal and offset')
        a=_array(plane[0],(3,),1.,'plane normal')
        if abs(np.linalg.norm(a)-1)>1e-10: raise PhysicsError('plane normal must be unit length')
        off=_scalar(plane[1],-100,100,'plane offset')
        if np.any(p@a<off): raise PhysicsError('initial particle center outside allowed plane half-space')
        pl.append((tuple(a),off))
    cs=_sequence(cylinders,32,'cylinders')
    if model==_MODELS[1] and cs: raise PhysicsError('plain sphere model does not accept cylinders')
    if model in _MODELS[2:] and not cs: raise PhysicsError('cylinder model requires at least one cylinder')
    if steps*(n*(n-1)//2+n*(len(pl)+2*len(cs)+1))>50_000_000 or (intervals+1)*n*13>4_000_000:
        raise PhysicsError('contact or output budget exceeded')
    if model==_MODELS[3] and (steps+1)*len(cs)*72>64*1024**2: raise PhysicsError('moving pose history budget exceeded')
    from .._inherited import granular3d, cylinder_contact, moving_boundary
    def fixed(c):
        if type(c) is not FixedCylinder: raise PhysicsError('expected FixedCylinder')
        center=_array(c.center,(3,),100.,'cylinder center');axis=_array(c.axis,(3,),1.,'cylinder axis')
        if abs(np.linalg.norm(axis)-1)>1e-10: raise PhysicsError('cylinder axis must be unit length')
        return cylinder_contact.Cylinder(tuple(center),tuple(axis),_scalar(c.half_length,.001,10,'half length'),_scalar(c.radius,.001,10,'cylinder radius'))
    converted=[]
    for c in cs:
        if model==_MODELS[3] and type(c) is PrescribedCylinder:
            f=fixed(c.cylinder);drift=_array(c.drift,(3,),10.,'drift');amp=_array(c.amplitude,(3,),1.,'amplitude');omega=_array(c.angular_velocity,(3,),100.,'angular velocity')
            freq=_scalar(c.frequency,0,100,'frequency');phase=_scalar(c.phase,-1e4,1e4,'phase')
            if freq*dt>.01 or np.linalg.norm(omega)*dt>.01: raise PhysicsError('moving boundary timestep guard')
            converted.append(moving_boundary.MovingCylinder(f,tuple(drift),tuple(amp),freq,phase,tuple(omega)))
        else: converted.append(fixed(c))
    kwargs=dict(velocities=v,angular_velocities=w,orientations=q,density=d,planes=pl,gravity=g,
                contact=granular3d.Contact(k,z,ct,mu),dt=dt,duration=duration,fps=fps)
    kernel={_MODELS[1]:granular3d.simulate,_MODELS[2]:cylinder_contact.simulate,_MODELS[3]:moving_boundary.simulate}[model]
    if model!=_MODELS[1]: kwargs['cylinders']=converted
    try: result=kernel(p,r,**kwargs)
    except (ValueError,FloatingPointError,OverflowError) as e: raise PhysicsError(f'contact calculation rejected: {e}') from e
    if result['positions'].shape!=(intervals+1,n,3): raise PhysicsError('unexpected sample count')
    expected=np.arange(intervals+1)/fps
    if not np.array_equal(result['time'],expected): raise PhysicsError('unexpected sample times')
    data={key:val for key,val in result.items() if isinstance(val,np.ndarray)}
    diag={key:val for key,val in result.items() if not isinstance(val,np.ndarray)}
    diag['high_overlap_warning']=bool(diag['max_relative_overlap']>.1)
    return _finish(model,fps,substeps,True,data,diag)


def simulate_discs(radii,birth,feed,*,intervals=30,fps=30,substeps=320,mu=.65,floor_mu=.65,width=4.,purpose='demonstration'):
    """Run original normalized-mass 2D soft-disc feed model, no angular DOF.

    Feed columns: x, z, horizontal speed. Vertical feed speed is fixed at -2.4.
    Samples exclude final endpoint. Active counts identify born particles.
    """
    _purpose(purpose);steps,dt,duration=_timing(intervals,fps,substeps)
    try: n=len(radii)
    except TypeError as e: raise PhysicsError('invalid radii') from e
    if not 1<=n<=256: raise PhysicsError('disc count outside [1,256]')
    r=_array(radii,(n,),.04,'radii')
    if np.any(r<.02): raise PhysicsError('disc radii limited to 20–40 mm visual scale')
    b=_array(birth,(n,),60.,'birth times');f=_array(feed,(n,3),10.,'feed')
    w=_scalar(width,.2,4.,'half width');fr=_scalar(mu,0,1.,'friction');ff=_scalar(floor_mu,0,1.,'floor friction')
    if np.any(b<0) or np.any(np.diff(b)<0) or np.any(b>=duration): raise PhysicsError('birth times must be sorted and within run')
    if np.any(np.abs(f[:,0])+r>w) or np.any(f[:,1]<r) or np.any(f[:,1]>4.) or np.any(np.abs(f[:,2])>5.): raise PhysicsError('invalid feed geometry or speed')
    if dt>1/9600: raise PhysicsError('disc timestep exceeds development guard')
    if steps*n*n>50_000_000 or intervals*n*2>4_000_000: raise PhysicsError('disc work or output budget exceeded')
    from .._inherited.granular import integrate
    try: pos,counts,rms,overlap,stats=integrate(r,b,f,mu=fr,dt=dt,duration=duration,fps=fps,floor_mu=ff,width=w)
    except (ValueError,FloatingPointError,OverflowError) as e: raise PhysicsError(f'disc calculation rejected: {e}') from e
    if pos.shape!=(intervals,n,2) or np.any(np.diff(counts)<0) or np.any(counts<0) or np.any(counts>n): raise PhysicsError('unexpected disc output')
    diagnostics=dict(max_overlap=float(stats[0]),wall_contact_steps=int(stats[1]),pair_contact_steps=int(stats[2]),max_speed=float(stats[3]),high_overlap_warning=bool(stats[0]>.1*r.min()))
    return _finish(_MODELS[0],fps,substeps,False,{'positions':pos,'active_counts':counts,'rms_speed':rms,'max_overlap':overlap,'radii':r,'time':np.arange(intervals)/fps},diagnostics)
