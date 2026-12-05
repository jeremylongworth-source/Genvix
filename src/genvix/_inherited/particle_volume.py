"""Artistic particle density rasterization, NOT CFD or radiative transport."""
import numpy as np,vtk
from scipy.ndimage import gaussian_filter
from vtk.util.numpy_support import numpy_to_vtk

def density_grid(state,bounds,shape=(80,80,96),sigma=1.25):
    state.validate();b=np.array(bounds,dtype=float).reshape(3,2);shape=tuple(shape)
    if len(shape)!=3 or any(type(n)!=int or n<2 for n in shape) or not np.isfinite(b).all() or np.any(b[:,1]<=b[:,0]) or sigma<=0:raise ValueError('invalid grid')
    # cell-centered histogram. Return x,y,z indexing; VTK flatten in Fortran order.
    h,_=np.histogramdd(state.xyz,bins=shape,range=b.tolist(),weights=state.rgba[:,3].astype(float)/255)
    d=gaussian_filter(h,sigma,mode='constant');return d.astype(np.float32)

def volume_actor(grid,bounds,reference_density):
    grid=np.asarray(grid,np.float32);b=np.asarray(bounds,float).reshape(3,2);shape=np.array(grid.shape)
    if grid.ndim!=3 or np.any(shape<2) or np.any(grid<0) or not np.isfinite(grid).all() or not np.isfinite(reference_density) or reference_density<=0:raise ValueError('invalid volume')
    spacing=(b[:,1]-b[:,0])/shape
    image=vtk.vtkImageData();image.SetDimensions(*shape);image.SetSpacing(*spacing);image.SetOrigin(*(b[:,0]+spacing/2));image.GetPointData().SetScalars(numpy_to_vtk(np.ravel(grid,order='F'),deep=True));mapper=vtk.vtkGPUVolumeRayCastMapper();mapper.SetInputData(image);mapper.SetBlendModeToComposite();mapper.AutoAdjustSampleDistancesOff();mapper.SetSampleDistance(float(min(spacing)*.65))
    c=vtk.vtkColorTransferFunction();c.AddRGBPoint(0,.20,.24,.30);c.AddRGBPoint(reference_density*.45,.47,.53,.62);c.AddRGBPoint(reference_density,.78,.82,.87)
    a=vtk.vtkPiecewiseFunction();a.AddPoint(0,0);a.AddPoint(reference_density*.08,.003);a.AddPoint(reference_density*.4,.08);a.AddPoint(reference_density,.24)
    prop=vtk.vtkVolumeProperty();prop.SetColor(c);prop.SetScalarOpacity(a);prop.SetScalarOpacityUnitDistance(float(min(spacing)*2));prop.SetInterpolationTypeToLinear();prop.ShadeOn();prop.SetAmbient(.36);prop.SetDiffuse(.72);prop.SetSpecular(.04)
    vol=vtk.vtkVolume();vol.SetMapper(mapper);vol.SetProperty(prop);return vol
