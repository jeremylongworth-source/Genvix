"""Reproducible VTK PBR laboratory: original geometry and synthetic HDR lighting."""
import argparse, json, time, math, platform
from pathlib import Path
import numpy as np, vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from PIL import Image,ImageDraw,ImageFont
MATS={'Steel':((.72,.75,.79),1.,.30),'Copper':((.95,.55,.32),1.,.23),'Brass':((.88,.71,.37),1.,.30),'Blue metal':((.055,.17,.27),.7,.38),'Painted blue':((.045,.20,.38),0.,.36),'Polymer':((.10,.12,.14),0.,.65)}
def environment():
    w,h=256,128; u,v=np.meshgrid((np.arange(w)+.5)/w,(np.arange(h)+.5)/h);p=2*np.pi*u;t=np.pi*v
    dirs=np.stack([np.sin(t)*np.cos(p),np.cos(t),np.sin(t)*np.sin(p)],-1);rgb=np.zeros((h,w,3),np.float32)+np.array([.12,.14,.18],np.float32)
    for center,k,e,c in [((-.6,.7,-.5),12,3.6,(1,.92,.78)),((.8,.5,.5),16,2.3,(.78,.88,1)),((-.1,.1,.99),36,3.,(1,1,1)),((0,1,0),6,1.3,(1,1,1))]:
        d=np.array(center,float);d/=np.linalg.norm(d);rgb+=np.exp(k*(dirs@d-1))[...,None]*e*np.array(c)
    img=vtk.vtkImageData();img.SetDimensions(w,h,1);img.GetPointData().SetScalars(numpy_to_vtk(rgb.reshape(-1,3),deep=True));tex=vtk.vtkTexture();tex.SetInputData(img);tex.SetColorModeToDirectScalars();tex.InterpolateOn();tex.MipmapOn();return tex

def actor(source,key):
    m=vtk.vtkPolyDataMapper();m.ScalarVisibilityOff()
    if isinstance(source,vtk.vtkPolyData):m.SetInputData(source)
    else:m.SetInputConnection(source.GetOutputPort())
    a=vtk.vtkActor();a.SetMapper(m);p=a.GetProperty();p.SetInterpolationToPBR();c,me,ro=MATS[key];p.SetColor(*c);p.SetMetallic(me);p.SetRoughness(ro);return a

def ring(r0,r1,z0,z1,key):
    b=min(.055,(r1-r0)/4,(z1-z0)/4);profile=[(r0+b,z0),(r1-b,z0),(r1,z0+b),(r1,z1-b),(r1-b,z1),(r0+b,z1),(r0,z1-b),(r0,z0+b)]
    pts=vtk.vtkPoints();polys=vtk.vtkCellArray();n=128
    for r,z in profile:
        for j in range(n):t=math.tau*j/n;pts.InsertNextPoint(r*math.cos(t),r*math.sin(t),z)
    for i in range(len(profile)):
        ni=(i+1)%len(profile)
        for j in range(n):
            k=(j+1)%n;polys.InsertNextCell(4)
            for q in (i*n+j,i*n+k,ni*n+k,ni*n+j):polys.InsertCellPoint(q)
    pd=vtk.vtkPolyData();pd.SetPoints(pts);pd.SetPolys(polys);norm=vtk.vtkPolyDataNormals();norm.SetInputData(pd);norm.ConsistencyOn();norm.AutoOrientNormalsOn();norm.SplittingOn();norm.SetFeatureAngle(40);norm.Update();return actor(norm.GetOutput(),key)
class Lab:
    def __init__(self,w,h):
        self.r=vtk.vtkRenderer();self.win=vtk.vtkRenderWindow();self.win.SetOffScreenRendering(1);self.win.SetSize(w,h);self.win.SetMultiSamples(0);self.win.AddRenderer(self.r);self.r.SetBackground(.025,.038,.059);self.r.SetBackground2(.09,.12,.17);self.r.GradientBackgroundOn();self.r.AutomaticLightCreationOff();self.r.SetUseFXAA(True)
        self.env=environment();self.r.UseImageBasedLightingOn();self.r.UseSphericalHarmonicsOn();self.r.SetEnvironmentTexture(self.env,False);self.r.GetEnvMapPrefiltered().SetPrefilterMaxSamples(64);self.r.GetEnvMapLookupTable().SetLUTSize(64);self.r.GetEnvMapLookupTable().SetLUTSamples(64)
        for pos,e,c in [((3,-4,6),1.1,(1,.95,.88)),((-4,-1,2),.55,(.78,.88,1)),((1,5,4),1.25,(.92,.97,1))]:
            l=vtk.vtkLight();l.SetLightTypeToSceneLight();l.SetPosition(*pos);l.SetFocalPoint(0,0,0);l.SetIntensity(e);l.SetColor(*c);self.r.AddLight(l)
        self.cap=vtk.vtkWindowToImageFilter();self.cap.SetInput(self.win);self.cap.ReadFrontBufferOff();self.cap.ShouldRerenderOff();self.w=w;self.h=h
    def camera(self,pos,target,scale):
        c=self.r.GetActiveCamera();c.ParallelProjectionOn();c.SetPosition(*pos);c.SetFocalPoint(*target);c.SetViewUp(0,0,1);c.SetParallelScale(scale);self.r.ResetCameraClippingRange()
    def snap(self):
        t=time.perf_counter();self.win.Render();self.cap.Modified();self.cap.Update();a=vtk_to_numpy(self.cap.GetOutput().GetPointData().GetScalars()).reshape(self.h,self.w,3);return Image.fromarray(a[::-1].copy()),time.perf_counter()-t

