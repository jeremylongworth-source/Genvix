"""Single static spotlight shadow map, adapted from WH-BM-001 v0.9.2/3.
Receiver-plane corrected bilinear PCF; opaque PBR polygon actors only.
Bake before attaching; detach/rebake if caster or light geometry changes.
"""
from dataclasses import dataclass
import math
import numpy as np
import vtk
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.util.misc import calldata_type

@dataclass
class DepthMap:
    depth: np.ndarray
    view: object
    tan_half: float
    near: float
    far: float
    light: object
    signature: tuple

def actors(r):
    c=r.GetActors(); c.InitTraversal()
    return [c.GetNextActor() for _ in range(c.GetNumberOfItems())]

def lights(r):
    c=r.GetLights(); c.InitTraversal()
    return [c.GetNextItem() for _ in range(c.GetNumberOfItems())]

def signature(r,l):
    rows=[]
    for a in actors(r):
        m=a.GetMapper(); m.Update(); data=m.GetInput(); mat=a.GetMatrix()
        rows.append((a.GetAddressAsString(''),tuple(mat.GetElement(i,j) for i in range(4) for j in range(4)),data.GetMTime() if data else None,a.GetVisibility(),a.GetProperty().GetOpacity(),m.GetNumberOfClippingPlanes(),a.GetProperty().GetFrontfaceCulling(),a.GetProperty().GetBackfaceCulling()))
    return (tuple(rows),tuple(l.GetPosition()),tuple(l.GetFocalPoint()),l.GetConeAngle(),l.GetLightType(),l.GetPositional(),tuple((x.GetAddressAsString(''),x.GetSwitch()) for x in lights(r)))

def bake(r,w,light,resolution=512,near=.1,far=30.):
    if w.GetRenderers().GetNumberOfItems()!=1 or light not in lights(r): raise ValueError('single renderer and scene light required')
    if not light.GetPositional() or light.GetLightType()!=vtk.VTK_LIGHT_TYPE_SCENE_LIGHT or light.GetTransformMatrix() is not None or not 0<light.GetConeAngle()<89: raise ValueError('untransformed scene spotlight required')
    if not isinstance(resolution,int) or not 32<=resolution<=4096 or not 0<near<far: raise ValueError('invalid depth map parameters')
    for a in actors(r):
        m=a.GetMapper()
        if not isinstance(m,vtk.vtkPolyDataMapper) or m.GetNumberOfClippingPlanes() or a.GetShaderProperty().GetNumberOfShaderReplacements() or a.HasTranslucentPolygonalGeometry() or a.GetProperty().GetOpacity()<1: raise ValueError('only opaque unclipped polygon actors without shader replacements supported')
    if r.GetVolumes().GetNumberOfItems(): raise ValueError('volume casters unsupported')
    cam=vtk.vtkCamera(); p=np.array(light.GetPosition()); q=np.array(light.GetFocalPoint()); d=q-p
    if np.linalg.norm(d)<1e-9: raise ValueError('degenerate light direction')
    d=d/np.linalg.norm(d); up=(0,0,1) if abs(d[2])<.9 else (0,1,0)
    cam.SetPosition(*p);cam.SetFocalPoint(*q);cam.SetViewUp(*up);cam.SetViewAngle(2*light.GetConeAngle());cam.SetClippingRange(near,far)
    old=r.GetActiveCamera(); size=w.GetSize(); ao=r.GetUseSSAO(); ms=w.GetMultiSamples()
    try:
        r.SetActiveCamera(cam);r.SetUseSSAO(False);w.SetMultiSamples(0);w.SetSize(resolution,resolution);w.Render()
        f=vtk.vtkWindowToImageFilter();f.SetInput(w);f.SetInputBufferTypeToZBuffer();f.ReadFrontBufferOff();f.ShouldRerenderOff();f.Update()
        z=vtk_to_numpy(f.GetOutput().GetPointData().GetScalars()).reshape(resolution,resolution).astype(np.float64)
        depth=np.ascontiguousarray(near*far/(far-z*(far-near)),dtype=np.float32)
        if not np.isfinite(depth).all() or depth.min()>=far*.999: raise RuntimeError('empty or invalid shadow depth map')
        view=vtk.vtkMatrix4x4();view.DeepCopy(cam.GetViewTransformMatrix())
    finally:
        r.SetActiveCamera(old);old.Modified();r.SetUseSSAO(ao);w.SetMultiSamples(ms);w.SetSize(*size);w.Render()
    return DepthMap(depth,view,math.tan(math.radians(light.GetConeAngle())),near,far,light,signature(r,light))

GLSL=r'''
uniform sampler2D pgDepth;
uniform mat4 pgViewToLight;
uniform float pgStrength, pgTan, pgNear, pgFar, pgBias;
uniform int pgRes;
float pgVisibility(vec3 pos, vec3 normal) {
    if(pgStrength<=0.0) return 1.0;
    vec3 v=(pgViewToLight*vec4(pos,1.0)).xyz;
    vec3 n=normalize(mat3(pgViewToLight)*normal);
    float d=-v.z;
    if(d<=pgNear || d>=pgFar) return 1.0;
    vec2 uv=0.5+v.xy/(2.0*pgTan*d);
    vec2 pixel=uv*float(pgRes)-0.5;
    ivec2 origin=ivec2(floor(pixel)); vec2 f=fract(pixel);
    if(any(lessThan(origin,ivec2(0))) || any(greaterThanEqual(origin,ivec2(pgRes-1)))) return 1.0;
    float sum=0.0;
    for(int y=0;y<2;y++) for(int x=0;x<2;x++) {
        ivec2 px=origin+ivec2(x,y);
        vec2 q=(vec2(px)+0.5)/float(pgRes);
        vec3 ray=vec3((2.0*q-1.0)*pgTan,-1.0);
        float den=dot(n,ray); float expected=d;
        if(abs(den)>0.08) { float e=dot(n,v)/den; if(abs(e-d)<0.15*d && e>pgNear && e<pgFar) expected=e; }
        float recorded=texelFetch(pgDepth,px,0).r;
        float visible=smoothstep(-pgBias,0.0,recorded-expected+pgBias);
        sum+=visible*(x==0?1.0-f.x:f.x)*(y==0?1.0-f.y:f.y);
    }
    return mix(1.0,sum,pgStrength);
}
'''
class DirectShadow:
    def __init__(self,r,w,depthmap,bias=.012,strength=1.):
        self.r=r; self.w=w; self.map=depthmap; self.bias=float(bias); self.strength=float(strength); self.callbacks=[];self.observed=set(); self.errors=[]; self.closed=False
        if not math.isfinite(self.bias) or not 0<self.bias or not 0<=self.strength<=1: raise ValueError('invalid shadow settings')
        self.check_scene(); idx=lights(r).index(depthmap.light); self.token=f'radiance = lightColor{idx};'
        targets=[a for a in actors(r) if a.GetProperty().GetLighting() and a.GetProperty().GetInterpolation()==vtk.VTK_PBR]
        if len({a.GetMapper().GetAddressAsString('') for a in targets})!=len(targets): raise ValueError('shared receiver mappers unsupported')
        if not targets or any(a.GetShaderProperty().GetNumberOfShaderReplacements() for a in targets): raise ValueError('eligible unmodified PBR receiver required')
        self.w.Render(); self.w.MakeCurrent(); self.tex=vtk.vtkTextureObject(); self.tex.SetContext(w); self.tex.SetInternalFormat(0x822E)
        n=depthmap.depth.shape[0]
        if not self.tex.Create2DFromRaw(n,n,1,vtk.VTK_FLOAT,depthmap.depth): raise RuntimeError('depth texture upload failed')
        self.tex.Activate(); self.unit=self.tex.GetTextureUnit()
        if self.unit<0: raise RuntimeError('no texture unit')
        for a in targets:
            sp=a.GetShaderProperty();sp.AddFragmentShaderReplacement('//VTK::Light::Dec',True,'//VTK::Light::Dec\n'+GLSL,False)
            replacement=f'radiance = lightColor{idx} * pgVisibility(vertexVC.xyz, normalVCVSOutput);'
            sp.AddFragmentShaderReplacement(self.token,False,replacement,False)
            m=a.GetMapper()
            @calldata_type(vtk.VTK_OBJECT)
            def cb(c,e,program):
                if not program: return
                if replacement not in program.GetFragmentShader().GetSource() or not program.IsUniformUsed('pgDepth'):
                    self.errors.append('shadow shader missing');return
                inv=vtk.vtkMatrix4x4(); vtk.vtkMatrix4x4.Invert(r.GetActiveCamera().GetViewTransformMatrix(),inv)
                v=vtk.vtkMatrix4x4();vtk.vtkMatrix4x4.Multiply4x4(depthmap.view,inv,v)
                # VTK 9.6.2 custom uniform upload expects transposed matrix.
                v.Transpose();program.SetUniformMatrix('pgViewToLight',v);program.SetUniformi('pgDepth',self.unit);program.SetUniformi('pgRes',n)
                for k,value in [('pgStrength',self.strength),('pgTan',depthmap.tan_half),('pgNear',depthmap.near),('pgFar',depthmap.far),('pgBias',self.bias)]:program.SetUniformf(k,value)
                self.observed.add(c.GetAddressAsString(''))
            tag=m.AddObserver(vtk.vtkCommand.UpdateShaderEvent,cb); self.callbacks.append((m,tag,a,cb))
    def check_scene(self):
        if signature(self.r,self.map.light)!=self.map.signature: raise RuntimeError('shadow map stale: detach and rebake')
    def render(self):
        if self.closed: raise RuntimeError('shadow object closed')
        if not math.isfinite(self.bias) or self.bias<=0 or not 0<=self.strength<=1: raise ValueError('invalid shadow settings')
        self.check_scene();self.w.Render()
        if self.errors or not self.observed: raise RuntimeError(f'shadow shader validation failed: {self.errors[:3]}')
    def close(self):
        if self.closed:return
        for m,tag,a,_ in self.callbacks:
            m.RemoveObserver(tag);sp=a.GetShaderProperty();sp.ClearFragmentShaderReplacement('//VTK::Light::Dec',True);sp.ClearFragmentShaderReplacement(self.token,False)
        self.w.MakeCurrent();self.tex.Deactivate();self.tex.ReleaseGraphicsResources(self.w);self.closed=True
