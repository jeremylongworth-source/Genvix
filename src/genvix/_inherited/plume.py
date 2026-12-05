"""Seekable artistic buoyant-plume field. Not CFD or a turbulence solver."""
import numpy as np
SHAPE=(96,80,160)
BOUNDS=((-1.05,1.05),(-.82,.82),(0,2.55))
class PlumeField:
    def __init__(self,coords):
        self.x,self.y,self.z=coords
        z=self.z
        self.u=np.clip((z-.50)/1.65,0,1)
        self.transition=self.u*self.u*(3-2*self.u)
        self.width=.045+.025*z+.24*self.transition
        self.fade=np.clip(z/.045,0,1)*np.clip((2.55-z)/.28,0,1)
    def density(self,phase):
        x,y,z=self.x,self.y,self.z;p=2*np.pi*(phase%1);g=self.transition
        # Upward phase transport, growing lateral displacement and angular deformation.
        a=11*z-3*p; b=17*z-5*p
        cx=g*(.15*np.sin(a)+.075*np.sin(b+.7));cy=g*(.13*np.cos(a+.8)+.08*np.sin(b))
        X=(x-cx)/self.width;Y=(y-cy)/self.width
        theta=np.arctan2(Y,X);r=np.sqrt(X*X+Y*Y)
        wave=theta*3+7*z-3*p+1.5*np.sin(5*z-2*p)
        shell=np.exp(-((r-(.74+.29*np.sin(wave)))/(.15+.10*(1-g)))**2)
        core=np.exp(-1.8*r*r)
        filaments=.55+.30*np.sin(15*z-4*p+6*X+3*np.sin(4*Y))+ .15*np.cos(8*Y-5*X+22*z-7*p)
        d=((1-g)*core+g*(.88*shell+.12*core))*((1-g)+g*np.clip(filaments,.025,1)**2)*self.fade/(1+.60*z)
        return np.ascontiguousarray(np.clip(d,0,1),dtype=np.float32)
    def rgba(self,phase,lit=True):
        d=self.density(phase)
        # Approximate side-light absorption, not multiple scattering.
        dx=float(self.x[1,0,0]-self.x[0,0,0]);tau=np.cumsum(d,axis=0,dtype=np.float32)*dx
        light=.22+.78*np.exp(-16*tau) if lit else np.ones_like(d)
        out=np.empty((*d.shape,4),np.uint8)
        for k,c in enumerate((.70,.80,.93)):out[...,k]=np.uint8(255*c*light)
        out[...,3]=np.uint8(np.clip(d*(.20+.22*(1-np.broadcast_to(self.transition,d.shape))),0,1)*255)
        return out
