"""Experimental VTK 9.6.2 dependent RGBA range stabilization with cropped calibration padding.
Not calibrated optical transport. Validate on each backend; never change an approved scene silently.
"""
import numpy as np
from .emission_volume import EmissionVolume
class FixedRangeVolume:
    def __init__(self,shape,bounds,opacity_scale=.95,alpha_max=44):
        self.shape=tuple(shape);self.bounds=np.asarray(bounds,float).reshape(3,2);self.alpha_max=int(alpha_max)
        if not 1<=self.alpha_max<=255:raise ValueError('invalid alpha maximum')
        pad=self.bounds.copy();dx=(pad[0,1]-pad[0,0])/self.shape[0];pad[0,1]+=3*dx
        self.inner=EmissionVolume((self.shape[0]+3,*self.shape[1:]),pad,opacity_scale)
        self.mapper=self.inner.mapper;self.prop=self.inner.prop;self.actor=self.inner.actor
        self.mapper.CroppingOn();self.mapper.SetCroppingRegionPlanes(*self.bounds.flatten());self.mapper.SetCroppingRegionFlagsToSubVolume()
        self.buffer=np.zeros((*self.inner.shape,4),np.uint8);self.buffer[-1,0,0]=[255,255,255,self.alpha_max]
    def coordinates(self):
        return np.meshgrid(*[np.linspace(a+(b-a)/(2*n),b-(b-a)/(2*n),n,dtype=np.float32) for (a,b),n in zip(self.bounds,self.shape)],indexing='ij',sparse=True)
    def update(self,rgba):
        if rgba.shape!=(*self.shape,4) or rgba.dtype!=np.uint8 or rgba[...,3].max()>self.alpha_max:raise ValueError('invalid fixed-range volume update')
        self.buffer[:self.shape[0]]=rgba;self.inner.update(self.buffer)
