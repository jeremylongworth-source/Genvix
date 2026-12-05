"""Reusable dependent RGBA volume with mutable voxel storage. Artistic display, not radiative transport."""
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk
class EmissionVolume:
    def __init__(self, shape, bounds, opacity_scale=0.6):
        self.shape=tuple(shape); self.bounds=np.asarray(bounds,float).reshape(3,2)
        if len(shape)!=3 or min(shape)<2 or not np.isfinite(self.bounds).all() or np.any(np.diff(self.bounds,axis=1)<=0) or not 0<opacity_scale<=1: raise ValueError('invalid volume configuration')
        self.data=np.zeros((np.prod(shape),4),np.uint8); self.vdata=numpy_to_vtk(self.data,deep=False); self.vdata.SetName('RGBA')
        self.image=vtk.vtkImageData(); self.image.SetDimensions(*shape); spacing=np.diff(self.bounds,axis=1)[:,0]/np.array(shape); self.image.SetSpacing(*spacing); self.image.SetOrigin(*(self.bounds[:,0]+spacing/2)); self.image.GetPointData().SetScalars(self.vdata)
        self.mapper=vtk.vtkGPUVolumeRayCastMapper(); self.mapper.SetInputData(self.image); self.mapper.SetBlendModeToComposite(); self.mapper.AutoAdjustSampleDistancesOff(); self.mapper.SetSampleDistance(float(min(spacing)*.9)); self.mapper.SetUseJittering(False)
        self.prop=vtk.vtkVolumeProperty(); self.prop.IndependentComponentsOff(); self.prop.SetInterpolationTypeToLinear(); self.prop.ShadeOff(); a=vtk.vtkPiecewiseFunction();a.AddPoint(0,0);a.AddPoint(1,opacity_scale);self.prop.SetScalarOpacity(a);self.prop.SetScalarOpacityUnitDistance(float(min(spacing)*.75)); self.actor=vtk.vtkVolume();self.actor.SetMapper(self.mapper);self.actor.SetProperty(self.prop)
    def update(self, rgba):
        if rgba.shape!=(*self.shape,4) or rgba.dtype!=np.uint8: raise ValueError('expected xyz RGBA uint8')
        self.data[:]=rgba.reshape(-1,4,order='F');self.vdata.Modified();self.image.Modified()
    def coordinates(self):
        return np.meshgrid(*[np.linspace(a+(b-a)/(2*n),b-(b-a)/(2*n),n,dtype=np.float32) for (a,b),n in zip(self.bounds,self.shape)],indexing='ij',sparse=True)
