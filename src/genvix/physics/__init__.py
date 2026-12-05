"""Bounded passive tracer advection. Trusted Python callbacks only."""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np
from ..core.timeline import Timeline
from .._inherited.advection import integrate

MAX_COORDINATES = 10_000_000
MAX_STEPS = 1_000_000
MAX_WORK = 50_000_000

@dataclass(frozen=True, slots=True)
class AdvectionResult:
    states: np.ndarray
    sample_interval: Fraction
    substeps: int

    def sample_time(self,index):
        if type(index) is not int or not 0 <= index < len(self.states):
            raise IndexError('sample index outside result')
        return index*self.sample_interval

    def qualification(self):
        return {'model':'passive_tracer_rk4','units':'SI (metres, seconds, metres/second)',
                'status':'bounded software verification; not application validated',
                'limitations':['prescribed velocity field','no forces, collisions or feedback','not Navier-Stokes','no automatic accuracy or stability guarantee']}


def advect(velocity, initial, sample_interval: Fraction, samples: int, substeps: int=4) -> AdvectionResult:
    """Integrate a trusted velocity callback at uniform physical sample times.

    Callback receives a read-only float64 (n,2 or 3) array and seconds, returns
    same-shape velocities. Exact sample timestamps; float64 RK4 integration.
    """
    if not callable(velocity): raise ValueError('velocity must be a trusted callable')
    if not isinstance(sample_interval,Fraction) or not Fraction(1,10**12)<=sample_interval<=86400:
        raise ValueError('sample_interval must be a Fraction in [1e-12,86400] seconds')
    if type(samples) is not int or not 1<=samples<=1_000_000 or type(substeps) is not int or not 1<=substeps<=4096:
        raise ValueError('invalid sample or substep count')
    if (samples-1)*sample_interval>86400: raise ValueError('physical duration exceeds 86400 seconds')
    raw=np.asarray(initial)
    if raw.ndim!=2 or raw.shape[0]<1 or raw.shape[1] not in (2,3) or raw.dtype.kind not in 'iuf':
        raise ValueError('initial state must be real nonempty (n,2 or 3)')
    steps=(samples-1)*substeps
    if raw.size*samples>MAX_COORDINATES or steps>MAX_STEPS or steps*raw.size>MAX_WORK:
        raise ValueError('advection budget exceeded')
    x=np.array(raw,dtype=np.float64,copy=True)
    if not np.isfinite(x).all(): raise ValueError('nonfinite initial state')
    def checked(state,t):
        if not np.isfinite(state).all() or not np.isfinite(t): raise ValueError('nonfinite intermediate state')
        snapshot=state.copy();snapshot.setflags(write=False)
        out=np.asarray(velocity(snapshot,t))
        if out.shape!=state.shape or out.dtype.kind not in 'iuf': raise ValueError('velocity must be real and match state shape')
        v=np.array(out,dtype=np.float64,copy=True)
        if not np.isfinite(v).all(): raise ValueError('nonfinite velocity')
        return v
    try:
        with np.errstate(over='raise', invalid='raise',divide='raise'):
            states=integrate(checked,x,1/float(sample_interval),samples,substeps)
    except FloatingPointError as exc:
        raise ValueError('nonfinite advection calculation') from exc
    states.setflags(write=False)
    return AdvectionResult(states,sample_interval,substeps)


def advect_timeline(velocity, initial, timeline: Timeline, substeps: int=4) -> AdvectionResult:
    if not isinstance(timeline,Timeline) or timeline.simulation_duration is None:
        raise ValueError('explicit physical simulation duration required')
    return advect(velocity,initial,timeline.simulation_duration/timeline.frame_count,timeline.frame_count,substeps)

from .contact import (PhysicsError, PhysicsResult, ContactParameters, FixedCylinder, PrescribedCylinder,
                      physics_models, model_qualification, simulate_spheres, simulate_discs)
