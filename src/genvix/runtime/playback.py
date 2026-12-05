"""Bounded W07.03 playback of sampled SI sphere trajectories; not a solver."""
from dataclasses import dataclass
from fractions import Fraction
from collections.abc import Mapping
import hashlib, json
import numpy as np
from ..physics.contact import PhysicsResult, model_qualification, PRECISION_NOTICE

class PlaybackError(ValueError):
    pass

@dataclass(frozen=True, slots=True)
class PhysicsPlayback:
    """Trusted in-memory result and one scene sphere ID per numerical particle."""
    result: PhysicsResult
    object_ids: tuple[str, ...]


def _array(value, shape, limit, name):
    if not isinstance(value,np.ndarray) or value.shape!=shape or value.dtype.kind not in 'iuf':
        raise PlaybackError(f'invalid {name} shape or dtype')
    a=np.array(value,dtype='<f8',order='C',copy=True)
    if not np.isfinite(a).all() or np.any(np.abs(a)>limit):
        raise PlaybackError(f'invalid {name} values')
    # Immutable bytes backing prevents mutation after validation.
    return np.frombuffer(a.tobytes(),dtype='<f8').reshape(shape)


def _slerp(a,b,f):
    # Scalar-first unit quaternions. q and -q represent the same orientation.
    if f==0: return a.copy()
    if f==1: return b.copy()
    dot=np.sum(a*b,axis=-1,keepdims=True)
    b=np.where(dot<0,-b,b);dot=np.clip(np.abs(dot),0,1)
    theta=np.arccos(dot);s=np.sin(theta)
    # Avoid cancellation and division by zero for nearly identical rotations.
    small=dot>.9995;safe=np.where(small,1,s)
    q=np.where(small,(1-f)*a+f*b,np.sin((1-f)*theta)/safe*a+np.sin(f*theta)/safe*b)
    return q/np.linalg.norm(q,axis=-1,keepdims=True)


def quaternion_matrix(q):
    """Active right-handed rotation matrix from a scalar-first unit quaternion."""
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                     [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                     [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]],dtype=np.float64)

@dataclass(frozen=True,slots=True)
class _PreparedPlayback:
    ids: tuple
    interval: Fraction
    positions: np.ndarray
    orientations: np.ndarray
    radii: np.ndarray
    identity: dict

    def sample(self,t):
        if not isinstance(t,Fraction) or not 0<=t<=self.interval*(len(self.positions)-1):
            raise PlaybackError('physical time outside sampled interval')
        offset=t/self.interval;i=offset.numerator//offset.denominator
        f=float(offset-i)
        if not f: return self.positions[i],self.orientations[i]
        return ((1-f)*self.positions[i]+f*self.positions[i+1],_slerp(self.orientations[i],self.orientations[i+1],f))


def prepare_playback(playback,doc,timeline,track_ids):
    if type(playback) is not PhysicsPlayback or type(playback.result) is not PhysicsResult:
        raise PlaybackError('expected PhysicsPlayback with PhysicsResult')
    result=playback.result
    if result.model not in ('soft_sphere_3d','fixed_cylinder_3d','moving_cylinder_3d') or result.endpoint_included is not True:
        raise PlaybackError('playback requires endpoint-inclusive SI sphere results; disc activation is unsupported')
    dt=result.sample_interval
    if not isinstance(dt,Fraction) or dt.numerator!=1 or not 1<=dt.denominator<=240:
        raise PlaybackError('invalid physical sampling interval')
    if type(result.substeps) is not int or not 1<=result.substeps<=20000:
        raise PlaybackError('invalid integration substeps')
    if not isinstance(result.states,Mapping) or not isinstance(result.diagnostics,Mapping):
        raise PlaybackError('invalid result mappings')
    raw=result.states.get('positions')
    if not isinstance(raw,np.ndarray) or raw.ndim!=3 or raw.shape[2]!=3:
        raise PlaybackError('invalid position history')
    n_samples,n,_=raw.shape
    if not 2<=n_samples<=3601 or not 1<=n<=128 or (n_samples-1)*dt>60 or (n_samples-1)*result.substeps>250000 or n_samples*n*13>4_000_000:
        raise PlaybackError('playback sample or resource budget exceeded')
    if timeline.simulation_duration != dt*(n_samples-1):
        raise PlaybackError('scene physical duration must equal the sampled physical duration')
    ids=playback.object_ids
    if not isinstance(ids,(tuple,list)) or len(ids)!=n or any(type(x) is not str for x in ids) or len(set(ids))!=n:
        raise PlaybackError('one unique sphere object ID per particle required')
    ids=tuple(ids);objects={o['id']:o['geometry'] for o in doc['objects']}
    positions=_array(raw,(n_samples,n,3),1e6,'positions')
    orientations=_array(result.states.get('orientations'),(n_samples,n,4),1.00000001,'orientations')
    norms=np.linalg.norm(orientations,axis=2,keepdims=True)
    if np.any(np.abs(norms-1)>1e-8): raise PlaybackError('unit scalar-first quaternions required')
    radii=_array(result.states.get('radii'),(n,),1.,'radii')
    if np.any(radii<.001): raise PlaybackError('invalid particle radii')
    times=_array(result.states.get('time'),(n_samples,),60.,'times')
    if not np.array_equal(times,np.arange(n_samples)/dt.denominator): raise PlaybackError('sample times do not match exact rational schedule')
    for i,k in enumerate(ids):
        if k not in objects or objects[k]['type']!='sphere': raise PlaybackError('playback target must be an existing sphere')
        if k in track_ids: raise PlaybackError('physics target conflicts with prescribed motion')
        if not np.isclose(float(objects[k]['radius']),radii[i],rtol=1e-12,atol=0): raise PlaybackError('scene sphere radius differs from numerical particle radius')
    d=dict(result.diagnostics)
    if d.get('engineering_use_qualified') is not False or d.get('precision_aperture_qualified') is not False or d.get('qualification_notice')!=PRECISION_NOTICE:
        raise PlaybackError('missing or inconsistent numerical qualification notice')
    if len(d)>64 or any(type(k) is not str or len(k)>128 or type(v) not in (str,int,float,bool,type(None)) or (isinstance(v,str) and len(v)>2048) for k,v in d.items()):
        raise PlaybackError('invalid diagnostics metadata')
    try: d=json.loads(json.dumps(d,sort_keys=True,allow_nan=False))
    except (ValueError,TypeError,OverflowError) as e: raise PlaybackError('invalid diagnostics metadata') from e
    identity={'contract':'w0703-sphere-playback-1','model':result.model,'object_ids':list(ids),'sample_interval':[dt.numerator,dt.denominator], 'sample_count':n_samples,'integration_substeps':result.substeps,'endpoint_included':True,'interpolation':'linear position; shortest-arc quaternion slerp','diagnostics':d,'qualification':model_qualification(result.model),'state_hashes':{k:{'shape':list(a.shape),'dtype':'<f8','sha256':hashlib.sha256(a.tobytes()).hexdigest()} for k,a in [('positions',positions),('orientations',orientations),('radii',radii),('time',times)]},'boundary_visualization':'not inferred; only explicitly authored scene geometry','source_authentication':'trusted caller result, not an authenticated solver certificate'}
    # Normalize accepted tiny numerical unit deviations after hashing input arrays.
    q=np.frombuffer((orientations/norms).astype('<f8').tobytes(),dtype='<f8').reshape(orientations.shape)
    return _PreparedPlayback(ids,dt,positions,q,radii,identity)
