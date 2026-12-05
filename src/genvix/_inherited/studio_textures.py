"""Controlled VTK studio fixture, original procedural assets."""
import argparse,json,math,time,platform,subprocess,tempfile,hashlib,statistics
from pathlib import Path
import numpy as np,vtk
from vtk.util.numpy_support import numpy_to_vtk
from PIL import Image,ImageDraw,ImageFont
from .studio_base import Lab,actor,MATS

def texture(data):
 h,w,_=data.shape; im=vtk.vtkImageData();im.SetDimensions(w,h,1);im.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(data.reshape(-1,3)),deep=True));t=vtk.vtkTexture();t.SetInputData(im);t.SetColorModeToDirectScalars();t.InterpolateOn();t.MipmapOn();return t

def softboxes():
 w,h=512,256;u,v=np.meshgrid((np.arange(w)+.5)/w,(np.arange(h)+.5)/h);p=2*np.pi*u;t=np.pi*v;dirs=np.stack([np.sin(t)*np.cos(p),np.cos(t),np.sin(t)*np.sin(p)],-1);rgb=np.zeros((h,w,3),np.float32)+np.array([.10,.12,.15],np.float32)
 for center,wh,e,col in [((-.7,.6,-.5),(.38,.68),4.2,(1,.94,.84)),((.8,.38,.6),(.2,.70),3.1,(.83,.92,1)),((-.1,.1,.99),(.17,.42),3.3,(1,1,1)),((0,1,.1),(.7,.55),1.7,(1,1,1))]:
  d=np.array(center,float);d/=np.linalg.norm(d);right=np.cross([0,1,0],d);right/=np.linalg.norm(right);up=np.cross(d,right);z=dirs@d;x=(dirs@right)/np.maximum(z,1e-6);y=(dirs@up)/np.maximum(z,1e-6);box=np.exp(-((np.abs(x)/wh[0])**6+(np.abs(y)/wh[1])**6))*(z>0);rgb+=(box[...,None]*e*np.array(col)).astype(np.float32)
 return texture(rgb)

def finish_map():
 n=512;y=np.arange(n)/n;rng=np.random.default_rng(921);height=sum(np.sin(math.tau*k*y+rng.uniform(0,math.tau))/(k**.9) for k in range(12,91));g=np.roll(height,-1)-np.roll(height,1);g=g/max(abs(g))*.24;normal=np.zeros((n,n,3),np.float32);normal[:,:,1]=-g[:,None];normal[:,:,2]=1;normal/=np.linalg.norm(normal,axis=2,keepdims=True);return np.uint8(np.clip(np.round((normal*.5+.5)*255),0,255))

def lathe(r0,r1,z0,z1,key,segments=192):
 b=min(.065,(r1-r0)/4,(z1-z0)/4);profile=[(r0+b,z0),(r1-b,z0),(r1,z0+b),(r1,z1-b),(r1-b,z1),(r0+b,z1),(r0,z1-b),(r0,z0+b)];pts=vtk.vtkPoints();cells=vtk.vtkCellArray();norms=[];uv=[];tan=[];lengths=[math.dist(profile[i],profile[(i+1)%len(profile)]) for i in range(len(profile))];total=sum(lengths);progress=0.
 for i,((ra,za),l) in enumerate(zip(profile,lengths)):
  rb,zb=profile[(i+1)%len(profile)];nr=(zb-za)/l;nz=-(rb-ra)/l;start=pts.GetNumberOfPoints()
  for j in range(segments+1):
   theta=math.tau*j/segments;c,s=math.cos(theta),math.sin(theta)
   for rr,zz,v in [(ra,za,progress/total),(rb,zb,(progress+l)/total)]:pts.InsertNextPoint(rr*c,rr*s,zz);norms.append((nr*c,nr*s,nz));uv.append((j/segments,v));tan.append((-s,c,0))
  for j in range(segments):
   a=start+2*j;b0=a+2
   for tri in [(a,b0,b0+1),(a,b0+1,a+1)]:
    cells.InsertNextCell(3)
    for x in tri:cells.InsertCellPoint(x)
  progress+=l
 pd=vtk.vtkPolyData();pd.SetPoints(pts);pd.SetPolys(cells)
 for vals,name,method in [(norms,'Normals','SetNormals'),(uv,'UV','SetTCoords'),(tan,'Tangents','SetTangents')]:
  arr=numpy_to_vtk(np.array(vals,np.float32),deep=True);arr.SetName(name);getattr(pd.GetPointData(),method)(arr)
 return actor(pd,key)

