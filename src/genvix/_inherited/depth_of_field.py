"""Deterministic multi-view thin-lens approximation for perspective VTK scenes.
Aperture radius and focus distance are in scene units; no physical f-stop calibration.
"""
import math
import numpy as np
import vtk
from vtkmodules.util.numpy_support import vtk_to_numpy

def lens_samples(count):
    if type(count) is not int or not 1<=count<=128: raise ValueError('samples must be integer 1..128')
    if count==1:return np.zeros((1,2))
    n=count//2; i=np.arange(n); angle=i*math.pi*(3-math.sqrt(5)); radius=np.sqrt((i+.5)/n)
    p=np.column_stack((radius*np.cos(angle),radius*np.sin(angle)))
    return np.concatenate((p,-p,np.zeros((count%2,2))))

def capture(w):
    f=vtk.vtkWindowToImageFilter();f.SetInput(w);f.SetInputBufferTypeToRGB();f.ReadFrontBufferOff();f.ShouldRerenderOff();f.Update()
    x,y,_=f.GetOutput().GetDimensions();return vtk_to_numpy(f.GetOutput().GetPointData().GetScalars()).reshape(y,x,3)[::-1].copy()

def linearize(a):
    a=np.asarray(a,dtype=np.float32)/255;return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)

def encode(a):
    a=np.clip(a,0,1);return np.rint(255*np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055)).astype(np.uint8)

def validate(r,w,focus,radius,count):
    lens_samples(count)
    c=r.GetActiveCamera()
    if w.GetRenderers().GetNumberOfItems()!=1 or tuple(r.GetViewport())!=(0.,0.,1.,1.):raise ValueError('one full-window renderer required')
    if c.GetParallelProjection() or c.GetUseOffAxisProjection() or c.GetUseExplicitProjectionTransformMatrix() or c.GetStereo() or w.GetStereoRender() or tuple(c.GetViewShear())!=(0.,0.,1.):raise ValueError('standard monoscopic perspective camera required')
    if c.GetUserTransform() or c.GetUserViewTransform():raise ValueError('camera user transforms unsupported')
    if not math.isfinite(focus) or not math.isfinite(radius) or radius<0 or not c.GetClippingRange()[0]<focus<c.GetClippingRange()[1]:raise ValueError('invalid focus/aperture')
    if radius>0 and count<2:raise ValueError('nonzero aperture requires at least two samples')
    return c

def apply_sample(c,original,aspect,focus,offset):
    p=np.array(original.GetPosition()); q=np.array(original.GetFocalPoint()); d=q-p;d/=np.linalg.norm(d)
    right=np.cross(d,original.GetViewUp());right/=np.linalg.norm(right);up=np.cross(right,d)
    dx,dy=offset;shift=dx*right+dy*up
    t=math.tan(math.radians(original.GetViewAngle())/2)
    tx,ty=(t,t/aspect) if original.GetUseHorizontalViewAngle() else (t*aspect,t)
    wx,wy=original.GetWindowCenter()
    c.SetPosition(*(p+shift));c.SetFocalPoint(*(q+shift));c.SetWindowCenter(wx-dx/(focus*tx),wy-dy/(focus*ty));c.Modified()

def render(r,w,focus_distance,aperture_radius=0.,samples=16,render_callback=None):
    """Return RGB uint8, restoring camera and central render even on failure.
    Callback may be DirectShadow.render; must render without changing camera/scene.
    Accumulates decoded display RGB, not HDR radiance. Scene must be frozen per sample.
    """
    c=validate(r,w,focus_distance,aperture_radius,samples);draw=render_callback or w.Render
    if aperture_radius==0:
        draw();return capture(w)
    original=vtk.vtkCamera();original.DeepCopy(c);aspect=w.GetSize()[0]/w.GetSize()[1];acc=None
    try:
        for uv in lens_samples(samples)*aperture_radius:
            apply_sample(c,original,aspect,focus_distance,uv);draw();a=linearize(capture(w));acc=a if acc is None else acc+a
        return encode(acc/samples)
    finally:
        c.DeepCopy(original);c.Modified();draw()
