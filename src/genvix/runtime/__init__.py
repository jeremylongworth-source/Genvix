"""Local animation and recovery APIs with documented execution limits."""
from dataclasses import asdict, dataclass
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
import hashlib, json, sys, math, platform, importlib.metadata
import numpy as np
from PIL import Image
from ..core.validation import _load_validated_scene
from .._workspace import ProductionError, check_file as _check_entry, run_directory, run_lock, replace_file
from ..render import RenderOptions,ObjectStyle,_prepare,_render,_vec,_options,RenderError
from ..media import encoder_capabilities,encode_frames,MediaError
from .lifecycle import CancellationToken, WorkerError, validate_controls, check_cancel
from .playback import PhysicsPlayback,PlaybackError,prepare_playback
from .recovery import atomic_run_file as _atomic, registered_stage, scan_workspace, reconcile_workspace


@dataclass(frozen=True,slots=True)
class MotionTrack:
    object_id: str
    end_translation: tuple
    end_rotation_degrees: tuple

@dataclass(frozen=True,slots=True)
class ProductionResult:
    run_directory: Path
    manifest_path: Path
    rendered_frames: int
    reused_frames: int
    status: str
    video_path: Path|None

MAX_FRAMES=600
MAX_TOTAL_PIXELS=300_000_000

def _canonical(v): return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False)
def _sha(b): return hashlib.sha256(b).hexdigest()
def _filehash(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def _json(path,data): _atomic(path,lambda f:f.write((_canonical(data)+'\n').encode()))
def _read(path):
    _check_entry(path)
    if path.stat().st_size>8_000_000: raise ProductionError('oversized run metadata')
    return json.loads(path.read_text())

def _record(root,i,state,o):
    p=root/f'{i:06d}.png';r=root/f'{i:06d}.json'
    _check_entry(p);_check_entry(r)
    try:
        row=_read(r)
        if row['index']!=i or row['state']!=state or _filehash(p)!=row['file_sha256']: return None
        with Image.open(p) as im:
            if im.format!='PNG' or im.mode!='RGB' or im.size!=(o.width,o.height): return None
            if _sha(np.asarray(im).tobytes())!=row['pixel_sha256']: return None
        return row
    except (OSError,ValueError,KeyError,TypeError): return None

def _write_frame(root,i,state,rgb,o):
    if rgb.dtype!=np.uint8 or rgb.shape!=(o.height,o.width,3): raise ProductionError('invalid RGB capture')
    p=root/f'{i:06d}.png'; _atomic(p,lambda f:Image.fromarray(rgb).save(f,format='PNG',compress_level=1))
    row={'index':i,'state':state,'file_sha256':_filehash(p),'pixel_sha256':_sha(rgb.tobytes())}
    _json(root/f'{i:06d}.json',row);return row

def _state(i,timeline,base,tracks):
    fraction=Fraction(i,timeline.frame_count)
    out={}
    for k,s in base.items():
        a=tracks.get(k)
        if a:
            interp=lambda x,y:[float(v+(w-v)*fraction) for v,w in zip(x,y)]
            out[k]={'translation':interp(s.translation,a.end_translation),'rotation_degrees':interp(s.rotation_degrees,a.end_rotation_degrees),'color':list(s.color)}
        else: out[k]={x:list(y) for x,y in asdict(s).items()}
    return {'presentation_time':TimelineRational(timeline.frame_time(i)), 'simulation_time':TimelineRational(timeline.simulation_time(i)), 'styles':out}

def TimelineRational(t): return None if t is None else [t.numerator,t.denominator]

def render_animation(scene_path, options=RenderOptions(), *, styles=None, tracks=(), frame_budget=None, playback=None, effects=(), execution="direct", worker_timeout=None, cancellation=None):
    """Render or resume a private local scene. frame_budget deliberately pauses after N newly rendered frames.

    Trusted workspace and trusted SDK arguments only. Linux EGL by default; explicit win32 experimental production; shared workspace locking.
    W07.03 supports trusted SI sphere trajectory playback alongside prescribed primitive motion.
    """
    if execution not in ('direct','isolated'): raise ProductionError('invalid execution mode')
    if execution=='direct' and (worker_timeout is not None or cancellation is not None):
        raise ProductionError('worker controls require isolated execution')
    if execution=='isolated': worker_timeout=validate_controls(worker_timeout,cancellation)
    check_cancel(cancellation)
    from .. import __version__
    scene=Path(scene_path)
    if scene.is_symlink() or not scene.is_file(): raise ProductionError('invalid scene path')
    with scene.open('rb') as f: input_bytes=f.read(1_048_577)
    if len(input_bytes)>1_048_576: raise ProductionError('scene exceeds input limit')
    result,doc=_load_validated_scene(scene)
    if not result.valid: raise ProductionError('invalid scene: '+', '.join(x.code for x in result.diagnostics[:8]))
    t=result.timeline;n=t.frame_count
    _options(options)
    from ..render.backend import select_backend
    selected_backend, _ = select_backend(options.backend, production=True)
    if n>MAX_FRAMES or n*options.width*options.height>MAX_TOTAL_PIXELS: raise ProductionError('production frame or total pixel budget exceeded')
    if frame_budget is not None and (type(frame_budget)!=int or not 1<=frame_budget<=n): raise ProductionError('invalid frame budget')
    if doc['output']['format']=='mp4' and (options.width%2 or options.height%2): raise ProductionError('MP4 requires even dimensions')
    ids=[x['id'] for x in doc['objects']]
    if doc['schema_version']=='0.2':
        if not isinstance(tracks,(tuple,list)) or tracks:
            raise ProductionError('schema 0.2 owns motion; SDK track overrides are not supported')
        tracks=tuple(MotionTrack(a['target'],tuple(map(float,a['translation']['to'])),tuple(map(float,a['rotation_degrees']['to']))) for a in doc.get('animation',{}).get('tracks',[]))
    prepared=_prepare(scene,options,styles)
    if prepared[0]!=doc or scene.read_bytes()!=input_bytes: raise ProductionError('scene changed during preparation')
    # Normalize and snapshot caller-owned values; never reread scene during frame rendering.
    base={k:ObjectStyle(tuple(float(v) for v in tr),tuple(float(v) for v in rot),tuple(float(v) for v in color)) for k,(_,tr,rot,color) in zip(ids,prepared[1])}
    if not isinstance(tracks,(tuple,list)) or len(tracks)>len(ids): raise ProductionError('invalid tracks')
    by_id={}
    for a in tracks:
        if not isinstance(a,MotionTrack) or a.object_id not in base or a.object_id in by_id: raise ProductionError('unknown or duplicate motion target')
        by_id[a.object_id]=MotionTrack(a.object_id,tuple(_vec(a.end_translation,'end translation',-1e6,1e6)),tuple(_vec(a.end_rotation_degrees,'end rotation',-36000,36000)))
    physical=None if playback is None else prepare_playback(playback,doc,t,by_id)
    bindings={} if physical is None else {k:i for i,k in enumerate(physical.ids)}
    # Bound particles must not also have trusted SDK style poses; use default color for 0.2.
    if physical is not None and styles is not None and any(k in styles for k in bindings):
        raise PlaybackError('physics target conflicts with SDK style override')
    from ..effects.composition import prepare_effects,effect_bounds,effect_state,evaluated_effects
    artistic=prepare_effects(effects,ids)
    def state_at(i):
        state=_state(i,t,base,by_id)
        if physical is not None:
            pos,ori=physical.sample(t.simulation_time(i))
            for k,j in bindings.items():
                row=state['styles'][k];row['translation']=pos[j].tolist()
                row.pop('rotation_degrees');row['orientation_wxyz']=ori[j].tolist()
        if artistic: state['effects']=effect_state(artistic,t.frame_time(i))
        return state
    def prepared_at(state):
        meshes=[]
        for k,(mesh,*_) in zip(ids,prepared[1]):
            row=state['styles'][k]
            meshes.append((mesh,np.asarray(row['translation']),np.asarray(row.get('orientation_wxyz',row.get('rotation_degrees'))),np.asarray(row['color'])))
        return (doc,meshes,*prepared[2:])
    # Full trajectory bounds, including the final physical boundary, not just end points.
    lows=[];highs=[]
    for k,(mesh,*_) in zip(ids,prepared[1]):
        radius=float(np.linalg.norm(mesh.vertices,axis=1).max())
        if k in bindings:
            points=physical.positions[:,bindings[k],:];a=points.min(axis=0);b=points.max(axis=0)
        else:
            a=np.asarray(base[k].translation);b=np.asarray(by_id[k].end_translation) if k in by_id else a
        lows.append(np.minimum(a,b)-radius);highs.append(np.maximum(a,b)+radius)
    for a,b in effect_bounds(artistic): lows.append(a);highs.append(b)
    lo=np.min(lows,axis=0);hi=np.max(highs,axis=0);center=(lo+hi)/2;radius=float(np.linalg.norm(hi-lo)/2)
    # First render identifies backend before cache acceptance.
    worker_run=None  # Initial backend probe precedes run identity and registration.
    def draw(i,state):
        p=prepared_at(state) if physical is not None or i else prepared
        kwargs={'effects':evaluated_effects(artistic,state['effects'])} if artistic else {}
        if execution=="isolated":
            from .worker import isolated_frame
            return isolated_frame(p,options,framing=(center,radius),worker_timeout=worker_timeout,cancellation=cancellation,workspace=worker_run,**kwargs)
        return _render(p,options,framing=(center,radius),**kwargs)
    first=draw(0,state_at(0))
    check_cancel(cancellation)
    cap=encoder_capabilities() if doc['output']['format']=='mp4' else None
    package_root=Path(__file__).resolve().parents[1]
    code={str(p.relative_to(package_root)):_filehash(p) for p in sorted(package_root.rglob('*')) if p.is_file() and p.suffix in ('.py','.json')}
    scene_hash=_sha(input_bytes)
    # Include validated normalized document via decimal string form, plus exact raw input hash.
    config={'contract':'w0702-1','scene_schema_version':doc['schema_version'],'genvix_version':__version__,'scene_sha256':scene_hash,'validated_scene_sha256':_sha(json.dumps(doc,sort_keys=True,default=str).encode()),'timeline':t.to_dict(),'options':json.loads(_canonical(asdict(options))),'styles':{k:asdict(v) for k,v in base.items()},'tracks':{k:asdict(v) for k,v in by_id.items()},'framing':{'center':center.tolist(),'radius':radius},'backend':first.backend,'renderer_info':first.renderer_info,'first_pixel_sha256':first.pixel_sha256,'python':sys.version,'platform':platform.platform(),'dependencies':{x:importlib.metadata.version(x) for x in ('numpy','vtk','Pillow','scipy','numba','jsonschema')},'source_hashes':code,'encoder':cap,'format':doc['output']['format']}
    config['platform_backend']={'host':sys.platform,'architecture':platform.machine().lower(),'selected':selected_backend,'experimental':selected_backend=='win32'}
    config['execution']={'mode':execution,'worker_protocol':'genvix-frame-job-1' if execution=='isolated' else None}
    if physical is not None: config['physics_playback']=physical.identity;config['contract']='w0703-1'
    if artistic: config['artistic_effects']=[a.identity for a in artistic];config['contract']='w0704-1'
    config=json.loads(_canonical(config));run_id=_sha(_canonical(config).encode());root=scene.parent.resolve(strict=True);raw=doc['output']['directory']
    out,run=run_directory(root,raw,run_id)
    with run_lock(run):
        cfg=run/'config.json';manifest=run/'manifest.json';video=run/'animation.mp4'
        # Inspect the complete workspace before discarding anything.
        stages=scan_workspace(run,n)
        if cfg.exists():
            try: existing=_read(cfg)
            except (ValueError,OSError,TypeError) as exc: raise ProductionError('invalid run configuration; manual review required') from exc
            if existing!=config: raise ProductionError('run configuration mismatch')
        else:
            # Only a registered interrupted initial config write may bootstrap.
            if any(p.name!='.lock' and p not in [x[0] for x in stages] for p in run.iterdir()) or any(
                d['kind']!='write' or d['target']!='config.json' for _,d in stages):
                raise ProductionError('unregistered run directory')
        recovery=reconcile_workspace(run,stages,n)
        if not cfg.exists(): _json(cfg,config)
        worker_run=run
        previous=None
        recovery['previous_status']='missing'
        if manifest.exists():
            recovery['previous_status']='invalid'
            try:
                from ..developer import inspect_run
                candidate=_read(manifest)
                if inspect_run(manifest)['ok'] and candidate.get('config')==config and candidate.get('run_id')==run_id:
                    previous=candidate;recovery['previous_status']=candidate['status']
            except (ValueError,OSError,TypeError): pass
        rows=[];rendered=reused=0
        def finish(status,output=None,error=None):
            data={'run_id':run_id,'status':status,'config':config,'frames':rows,'expected_frames':n,'rendered_this_invocation':rendered,'reused_this_invocation':reused,'video':output,'error':error,'recovery':recovery,'qualification':{'engineering_use_qualified':False,'precision_aperture_qualified':False,'PHY-004':'40.02 and 40.2 mm spheres falsely passed a nominal 40 mm aperture; no rigid exclusion claim.'}}
            data['qualification']['production_platform']='experimental_unqualified_windows' if selected_backend=='win32' else 'bounded_linux_egl'
            if physical is not None: data['qualification']['physics_playback']=physical.identity['qualification']
            if artistic: data['qualification']['artistic_effects']='Procedural visual effects only; no CFD, combustion, radiative transfer or physics coupling.'
            _json(manifest,data)
            return ProductionResult(run,manifest,rendered,reused,status,video if output else None)
        finish('running')
        try:
            for i in range(n):
                check_cancel(cancellation)
                state=state_at(i);row=_record(run,i,state,options)
                if row is not None:
                    if i==0 and row['pixel_sha256']!=first.pixel_sha256: row=None
                    else: reused+=1
                if row is None:
                    if frame_budget is not None and rendered>=frame_budget: return finish('paused')
                    if i==0: r=first
                    else:
                        r=draw(i,state)
                    check_cancel(cancellation)
                    row=_write_frame(run,i,state,r.rgb,options);rendered+=1
                rows.append(row)
            check_cancel(cancellation)
            # Revalidate entire sequence before encoding.
            if any(_record(run,i,row['state'],options)!=row for i,row in enumerate(rows)): raise ProductionError('frame cache changed before finalization')
            check_cancel(cancellation)
            output=None
            if cap:
                old=previous.get('video') if isinstance(previous,dict) and previous.get('status')=='succeeded' else None
                if rendered==0 and isinstance(old,dict) and video.exists() and old.get('sha256')==_filehash(video) and previous.get('frames')==rows:
                    output=old
                else:
                    with registered_stage(run,'encoder') as tmp:
                        dest=tmp/'animation.mp4';probe=encode_frames(run,dest,width=options.width,height=options.height,fps=t.fps,count=n,capabilities=cap)
                        check_cancel(cancellation)
                        replace_file(dest,video);output={'sha256':_filehash(video),'filename':video.name,'probe':probe}
            return finish('succeeded',output)
        except WorkerError as exc:
            status={'WORKER_TIMEOUT':'timed_out','WORKER_CANCELLED':'cancelled'}.get(exc.code,'failed')
            finish(status,error=str(exc)[:500]);raise
        except KeyboardInterrupt:
            if execution=='isolated':
                finish('cancelled',error='WORKER_CANCELLED: supervisor interrupted')
            raise
        except Exception as exc:
            finish('failed',error=str(exc)[:500]);raise
