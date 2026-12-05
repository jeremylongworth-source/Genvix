"""Masked horizontal-plane reflection compositing, perspective camera, plane z=0.
Display-referred sRGB approximation; not ray tracing.
"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter
def weights(cam,width,height):
 p=np.array(cam.GetPosition());f=np.array(cam.GetFocalPoint())-p;f/=np.linalg.norm(f);right=np.cross(f,cam.GetViewUp());right/=np.linalg.norm(right);up=np.cross(right,f);k=math.tan(math.radians(cam.GetViewAngle()/2));x=(2*(np.arange(width)+.5)/width-1)*width/height*k;y=(1-2*(np.arange(height)+.5)/height)*k;den=np.sqrt(1+x[None,:]**2+y[:,None]**2);cos=np.clip(-(f[2]+x[None,:]*right[2]+y[:,None]*up[2])/den,0,1);return cos,p[2]/np.maximum(cos,.001)
def linear(a):
 x=a.astype(np.float32)/255.;return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def srgb(x):return np.uint8(np.clip(np.where(x<=.0031308,12.92*x,1.055*np.maximum(x,0)**(1/2.4)-.055),0,1)*255+.5)
def composite(base,refl,mask,cam,strength=1.):
 h,w=base.shape[:2];cos,dist=weights(cam,w,h);mix=np.clip((.045+.52*(1-cos)**5)*strength,0,.33)*mask
 reflected=linear(refl);a=gaussian_filter(reflected,(2.6*h/900,1.5*w/1600,0));b=gaussian_filter(reflected,(7*h/900,3.5*w/1600,0));q=np.clip((dist-2)/16,0,1)[...,None];reflection=a*(1-q)+b*q
 out=srgb(linear(base)*(1-mix[...,None])+reflection*mix[...,None]);out[mask==0]=base[mask==0];return out,mix

LUT=linear(np.arange(256,dtype=np.uint8))
def bounds(mask,sy,sx):
    y,x=np.nonzero(mask)
    if not len(y):return None
    h,w=mask.shape;py=math.ceil(4*sy);px=math.ceil(4*sx)
    return (slice(max(0,int(y.min())-py),min(h,int(y.max())+py+1)),slice(max(0,int(x.min())-px),min(w,int(x.max())+px+1)))

def composite_crop(base,refl,mask,cam,strength=1.):
    h,w=mask.shape;cos,dist=weights(cam,w,h);mix=np.clip((.045+.52*(1-cos)**5)*strength,0,.33)*mask
    roi=bounds(mask,7*h/900,3.5*w/1600);out=base.copy()
    if roi is None:return out,mix
    r=LUT[refl[roi]];a=gaussian_filter(r,(2.6*h/900,1.5*w/1600,0));b=gaussian_filter(r,(7*h/900,3.5*w/1600,0));q=np.clip((dist[roi]-2)/16,0,1)[...,None];rr=a*(1-q)+b*q
    m=mix[roi][...,None];p=srgb(LUT[base[roi]]*(1-m)+rr*m);sel=mask[roi]!=0;out[roi][sel]=p[sel];return out,mix


def compare(a,b):
    d=np.abs(a.astype(np.int16)-b.astype(np.int16));mse=np.mean(d.astype(float)**2)
    return dict(mae=float(d.mean()),max=int(d.max()),changed_fraction=float(np.any(d!=0,axis=2).mean()),fraction_over_8=float(np.any(d>8,axis=2).mean()),psnr_db=float(10*np.log10(255**2/mse)) if mse else None,exact=bool(not d.any()))

