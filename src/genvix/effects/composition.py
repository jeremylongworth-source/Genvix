"""W07.04 trusted SDK effect samples, explicit presentation-time holds.
No callback, fluid coupling, scene-file execution or physical effect semantics.
"""
from dataclasses import dataclass
from fractions import Fraction
import hashlib, re
import numpy as np
from . import (EffectError, ParticleSample, VolumeSample, DensitySample,
               _particle, _volume, _density, _real, MAX_PARTICLES, MAX_VOXELS)
from ..render import _vec

MAX_EFFECTS=8
MAX_SAMPLES=120
MAX_SAMPLE_BYTES=128*1024*1024

@dataclass(frozen=True, slots=True)
class EffectTrack:
    effect_id: str
    samples: tuple
    sample_interval: Fraction=Fraction(1,1)
    translation: tuple=(0.,0.,0.)
    metres_per_unit: float=1.
    opacity_scale: float=.95
    reference_density: float=1.
    emissive: bool=False

@dataclass(frozen=True, slots=True)
class _Sample:
    kind: str
    arrays: tuple
    bounds: tuple
    lo: tuple
    hi: tuple
    identity: dict

@dataclass(frozen=True, slots=True)
class _Track:
    samples: tuple
    interval: Fraction
    identity: dict
    def index(self,time):
        return min(len(self.samples)-1,int(time//self.interval))

# Immutable backing bytes, not merely a writable ndarray with a flag cleared.
def _freeze(a):
    a=np.ascontiguousarray(a)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)

def _sample(s,scale,shift):
    if isinstance(s,ParticleSample):
        p=_particle(s);x=_freeze((p.xyz.astype(np.float64)*scale+shift).astype(np.float32));r=_freeze((p.radius.astype(np.float64)*scale).astype(np.float32));c=_freeze(p.rgba)
        if not np.isfinite(x).all() or not np.isfinite(r).all() or np.any(r<=0):raise EffectError('invalid transformed particles')
        lo=(x-3*r[:,None]).min(axis=0);hi=(x+3*r[:,None]).max(axis=0);kind='particles';arrays=(x,r,c);bounds=()
    elif isinstance(s,(VolumeSample,DensitySample)):
        if isinstance(s,VolumeSample): _,b,a=_volume(s);kind='rgba_volume'
        else: a,b=_density(s);kind='density_volume'
        b=np.asarray(b)*scale+shift[:,None];lo=b[:,0];hi=b[:,1];bounds=tuple(tuple(map(float,p)) for p in b);arrays=(_freeze(a),)
    else:raise EffectError('unsupported combined effect sample')
    if not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.max(np.abs([lo,hi]))>1e6 or np.any(hi<=lo):raise EffectError('invalid transformed effect extent')
    identity={'kind':kind,'bounds':bounds,'arrays':[{'dtype':a.dtype.str,'shape':list(a.shape),'sha256':hashlib.sha256(a.tobytes()).hexdigest()} for a in arrays]}
    return _Sample(kind,arrays,bounds,tuple(map(float,lo)),tuple(map(float,hi)),identity)

def prepare_effects(tracks,object_ids=()):
    if not isinstance(tracks,(tuple,list)) or len(tracks)>MAX_EFFECTS:raise EffectError('invalid effect track count')
    out=[];seen=set(object_ids);total=particles=voxels=0;sample_count=0;volume_tracks=0
    for t in tracks:
        if not isinstance(t,EffectTrack) or not isinstance(t.effect_id,str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}',t.effect_id) or t.effect_id in seen:raise EffectError('invalid or duplicate effect identifier')
        seen.add(t.effect_id)
        if not isinstance(t.samples,(tuple,list)) or not 1<=len(t.samples)<=MAX_SAMPLES:raise EffectError('invalid sample count')
        sample_count+=len(t.samples)
        if sample_count>MAX_SAMPLES:raise EffectError('aggregate effect sample count exceeded')
        if not isinstance(t.sample_interval,Fraction) or not Fraction(1,240)<=t.sample_interval<=60:raise EffectError('invalid presentation sample interval')
        scale=_real(t.metres_per_unit,1e-4,100,'metres per unit');shift=_vec(t.translation,'effect translation',-1e6,1e6)
        opacity=_real(t.opacity_scale,.01,1,'opacity scale');ref=_real(t.reference_density,1e-6,MAX_PARTICLES,'reference density')
        if type(t.emissive) is not bool:raise EffectError('emissive must be boolean')
        samples=[]
        for s in t.samples:
            a=_sample(s,scale,shift);total+=sum(x.nbytes for x in a.arrays)
            if total>MAX_SAMPLE_BYTES:raise EffectError('aggregate effect snapshot byte budget exceeded')
            samples.append(a)
        kinds={a.kind for a in samples}
        if len(kinds)!=1:raise EffectError('effect track sample kinds must match')
        kind=samples[0].kind
        if kind!='rgba_volume' and opacity!=.95 or kind!='density_volume' and ref!=1. or kind!='particles' and t.emissive:raise EffectError('inapplicable effect rendering option')
        if kind=='particles':particles+=max(len(a.arrays[0]) for a in samples)
        else:
            volume_tracks+=1;voxels+=max(np.prod(a.arrays[0].shape[:3]) for a in samples)
        if particles>MAX_PARTICLES or voxels>MAX_VOXELS or volume_tracks>1:raise EffectError('aggregate per-frame effect budget exceeded (one volume maximum)')
        identity={'id':t.effect_id,'sample_interval':[t.sample_interval.numerator,t.sample_interval.denominator],'timing':'presentation-time left hold; final sample held','metres_per_unit':scale,'translation':shift.tolist(),'opacity_scale':opacity,'reference_density':ref,'emissive':t.emissive,'samples':[s.identity for s in samples],'classification':'artistic visual effect; not physical simulation'}
        out.append(_Track(tuple(samples),t.sample_interval,identity))
    return tuple(out)

def effect_bounds(tracks):
    return [(s.lo,s.hi) for t in tracks for s in t.samples]

def effect_state(tracks,time):
    return {t.identity['id']:t.index(time) for t in tracks}

def evaluated_effects(tracks,state):
    return tuple((t.samples[state[t.identity['id']]],t.identity) for t in tracks)

def add_effect_actors(renderer,effects):
    from .._inherited.particles import GaussianCloud,ParticleState
    from .._inherited.emission_volume import EmissionVolume
    from .._inherited.particle_volume import volume_actor
    owners=[]
    for s,identity in effects:
        if s.kind=='particles':
            owner=GaussianCloud(len(s.arrays[0]),identity['emissive']);owner.update(ParticleState(*s.arrays));renderer.AddActor(owner.actor)
        elif s.kind=='rgba_volume':
            rgba=s.arrays[0];owner=EmissionVolume(rgba.shape[:3],s.bounds,identity['opacity_scale']);owner.update(rgba);renderer.AddVolume(owner.actor)
        else:
            owner=volume_actor(s.arrays[0],s.bounds,identity['reference_density']);renderer.AddVolume(owner)
        owners.append(owner)
    return owners

def render_combined_preview(scene_path,options=None,*,styles=None,effects=(),presentation_time=Fraction(0)):
    from ..render import RenderOptions,_prepare,_render
    if not isinstance(presentation_time,Fraction) or not 0<=presentation_time<=60:raise EffectError('invalid preview presentation time')
    options=RenderOptions() if options is None else options
    p=_prepare(scene_path,options,styles);tracks=prepare_effects(effects,[o['id'] for o in p[0]['objects']])
    return _render(p,options,effects=evaluated_effects(tracks,effect_state(tracks,presentation_time)))
