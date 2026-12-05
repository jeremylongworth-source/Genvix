"""Original static artistic emission/dust volume. Not radiative transfer or an astronomical reconstruction."""
import numpy as np
from scipy.ndimage import zoom
SHAPE=(168,140,200)
BOUNDS=((-2.45,2.45),(-2.05,2.05),(-3.,3.))
STAR=np.array([.52,-.62,.48],np.float32)

def noise(shape,seed):
    rng=np.random.default_rng(seed);out=np.zeros(shape,np.float32)
    for n,a in [(5,.23),(10,.24),(20,.23),(40,.18),(80,.10),(130,.055)]:
        low=rng.normal(size=(n, max(3,round(n*.83)),round(n*1.25))).astype(np.float32)
        z=zoom(low,np.array(shape)/np.array(low.shape),order=1,mode='reflect',prefilter=False)
        out+=a*z[:shape[0],:shape[1],:shape[2]]
    return out

def build_field(coordinates,seed=808,dust_strength=1.):
    if not 0<=dust_strength<=1: raise ValueError("dust strength must be 0..1")
    x,y,z=coordinates;n=noise(SHAPE,seed);m=noise(SHAPE,seed+1)
    # Irregular cloud envelope and a star-adjacent hollow. Static illustrative morphology.
    d=np.sqrt(((x-STAR[0])/.94)**2+((y-STAR[1])/.95)**2+((z-STAR[2])/1.12)**2)
    envelope=np.exp(-((x+.14+.33*np.sin(1.1*z))/1.50)**4-((y-.20)/1.65)**4-((z+.18)/2.38)**4)
    cavity=np.clip((d-.45+.44*n)/.75,0,1)
    filament=np.exp(-((n+.12*np.sin(6*z+3*x)-.025)/.095)**2)
    clump=np.clip(.25+1.55*n+.30*filament,0,1)**1.7
    gas=np.clip(envelope*cavity*clump,0,1)
    rim=np.exp(-((d-1.05-.36*n)/.54)**2)
    uv=np.exp(-.31*d*d);excite=np.clip(.25+1.35*uv+.65*rim,0,1)
    # Long dusty foreground ridges, broken up with independent coherent noise.
    lane=np.exp(-((x+.67+.42*np.sin(1.85*z)+.22*m)/.34)**2-((y+.80+.16*np.cos(2*z))/.53)**2)
    lane2=np.exp(-((x-1.1+.32*np.sin(1.4*z+1)+.20*n)/.27)**2-((y+.1)/.65)**2)
    dust=np.clip((lane+.58*lane2)*envelope*np.clip(.70+1.25*m,0,1.4)*np.clip((d-.63)/.5,0,1),0,1)
    # Emission and dark absorptive display mixed within a single volume to preserve depth order.
    # Not a solution of wavelength-dependent transfer or ionization balance.
    emission=gas*excite; a_em=.050*gas; a_dust=.14*dust*dust_strength
    a=a_em+a_dust; mix=a_em/np.maximum(a,1e-8)
    warm=np.clip(.40+.65*rim+.27*m,0,1);strength=np.clip(.23+.56*excite+.85*n+.26*filament,0,1)
    cool=np.array([.22,.43,.89],np.float32);hot=np.array([1.,.41,.49],np.float32)
    col=(cool+(hot-cool)*warm[...,None])*strength[...,None]
    col=col*mix[...,None]+np.array([.035,.021,.032],np.float32)*(1-mix[...,None])
    rgba=np.uint8(np.clip(np.concatenate((col,a[...,None]),axis=3)*255+.5,0,255))
    return rgba,gas,dust,excite
