"""Read-only developer discovery and bounded diagnostics. Not a security audit."""
import hashlib
import importlib.metadata as metadata
import json
import platform
import re
import stat
from ._workspace import _reparse
import subprocess
import sys
from pathlib import Path

from .media import encoder_capabilities, MediaError

DEPENDENCIES = ('jsonschema', 'numpy', 'vtk', 'scipy', 'Pillow', 'numba')
MANIFEST_LIMIT = 8_000_000
_HASH = re.compile(r'[0-9a-f]{64}\Z')


def capabilities():
    """Return implemented capabilities, not a claim of host readiness."""
    from . import __version__
    from .render import MAX_PIXELS, MAX_OBJECTS
    from .runtime import MAX_FRAMES, MAX_TOTAL_PIXELS
    from .render.backend import backend_capabilities
    return {'diagnostic_version': 1, 'genvix_version': __version__,
            'render_backends': backend_capabilities(), 'production_execution': {'default':'direct','isolated':'one subprocess per frame; Linux EGL or explicit experimental Win32','worker_protocol':'genvix-frame-job-1','hard_timeout':True,'cancellation':True,'timeout_scope':'isolated child only; default 120 s, 0.05 to 600 s','cancellation_scope':'isolated worker and frame boundaries; not whole-job or encoder interruption'}, 'workspace': {'linux_lock':'flock','windows_lock':'msvcrt byte-range (unqualified)','native_windows_tested':False,'native_windows_production_qualified':False,'trusted_local_only':True,'registered_recovery':True,'abandoned_child_stages':'retained; manual review required','initial_probe_recovery':False},
            'schema_versions': ['0.1', '0.2'], 'qualified_host': 'Linux x86_64 EGL software rendering (tested environment only)',
            'cli': ['version','validate','preview','render','capabilities','doctor','inspect-run'],
            'geometry': ['box','sphere','cylinder'], 'declarative_motion': 'whole-duration linear translation and Euler rotation (0.2)',
            'trusted_sdk': ['planar_bend','passive_advection','contact_demonstrations','sphere_playback','particles','one_volume_composition'],
            'output': {'png': {'external_encoder_required': False}, 'mp4': {'external_encoder_required': True,'required':['ffmpeg','ffprobe','libx264','zscale','h264_metadata']}},
            'limits': {'preview_pixels': MAX_PIXELS, 'objects': MAX_OBJECTS, 'production_frames': MAX_FRAMES, 'production_total_pixels': MAX_TOTAL_PIXELS},
            'unsupported': ['qualified_native_windows_production','qualified_windows_preview','qualified_gpu','declarative_physics','declarative_effects','whole_job_hard_timeout','security_sandbox'],
            'qualification': {'engineering_use_qualified':False,'precision_aperture_qualified':False,'PHY-004':'40.02 and 40.2 mm spheres falsely passed a nominal 40 mm aperture.'}}


def _probe_render(backend="auto"):
    # Fixed code, no user-supplied input, no scene execution. Timeout isolates this
    # diagnostic only; production defaults to direct rendering.
    code = '''import json, tempfile, sys
from pathlib import Path
from genvix import render_preview, RenderOptions
with tempfile.TemporaryDirectory() as d:
 p=Path(d)/"probe.json"
 p.write_text(json.dumps({"schema_version":"0.1","project":{"id":"doctor","units":"SI"},"objects":[{"id":"box","geometry":{"type":"box","width":0.1,"height":0.1,"depth":0.1}}],"timeline":{"duration_seconds":1,"fps":1},"output":{"directory":"outputs","format":"png"}}))
 r=render_preview(p,RenderOptions(64,64,backend=sys.argv[1]))
 print(json.dumps({"backend":r.backend,"pixel_sha256":r.pixel_sha256,"vtk_version":r.vtk_version}))
'''
    p = subprocess.run([sys.executable, '-B', '-c', code, backend], stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=30, check=True)
    result = json.loads(p.stdout)
    from .render.backend import select_backend
    _, expected = select_backend(backend)
    if result.get('backend') != expected or not _HASH.fullmatch(result.get('pixel_sha256','')):
        raise ValueError('unexpected probe result')
    return result


def doctor(*, video=False, probe_render=False, backend="auto"):
    """Check metadata; optionally probe local rendering and/or external media tools.

    A successful metadata check is not platform certification or a render test.
    """
    checks=[]
    def add(code, status, detail): checks.append({'code':code,'status':status,'detail':detail})
    add('PYTHON_VERSION', 'pass' if sys.version_info[:2]==(3,13) else 'fail', platform.python_version())
    from .render.backend import select_backend, RenderError
    selected=None
    try:
        selected, _ = select_backend(backend, production=True)
    except (RenderError, ImportError, OSError):
        pass
    add('HOST_PLATFORM','pass' if selected else 'fail', {'os':sys.platform,'machine':platform.machine(),'requested_backend':backend,'selected_backend':selected,'experimental':selected=='win32','native_windows_production_qualified':False})
    requirements = dict(zip(DEPENDENCIES, ('>=4.26,<5','==2.3.5','==9.6.2','==1.17.0','==12.3.0','==0.65.1')))
    for name,required in requirements.items():
        try:
            version=metadata.version(name)
            # Deliberately conservative: exact pins and stable jsonschema 4.x releases.
            stable=re.fullmatch(r'(\d+)\.(\d+)(?:\.\d+)*', version)
            matches=(version==required[2:]) if required.startswith('==') else bool(stable and int(stable[1])==4 and int(stable[2])>=26)
            add('DEPENDENCY_'+name.upper(),'pass' if matches else 'fail', {'installed':version,'required':required})
        except metadata.PackageNotFoundError:
            add('DEPENDENCY_'+name.upper(),'fail', {'installed':None,'required':required})
    if probe_render and not any(c['status']=='fail' for c in checks):
        try: add('RENDER_PROBE','pass',_probe_render(backend))
        except (OSError,subprocess.SubprocessError,ValueError,TypeError,AttributeError): add('RENDER_PROBE','fail','bounded local render probe failed')
    else: add('RENDER_PROBE','not_checked','use probe_render=True or --probe-render; requires supported host and dependencies')
    if video:
        try:
            c=encoder_capabilities()
            add('EXTERNAL_ENCODER','pass',{k:c[k] for k in ('ffmpeg_version','ffprobe_version','ffmpeg_sha256','ffprobe_sha256')})
        except (MediaError,OSError,KeyError,ValueError): add('EXTERNAL_ENCODER','fail','local ffmpeg/ffprobe or required encoder capabilities unavailable')
    else: add('EXTERNAL_ENCODER','not_required','PNG does not require external media tools')
    return {'diagnostic_version':1,'ok':not any(c['status']=='fail' for c in checks),'checks':checks,'qualification':capabilities()['qualification']}


def _unique(pairs):
    out={}
    for k,v in pairs:
        if k in out: raise ValueError('duplicate JSON key')
        out[k]=v
    return out


def _reject_constant(_): raise ValueError('nonfinite JSON number')


def inspect_run(path):
    """Read and structurally inspect a local manifest. No referenced file is opened.

    This verifies the config identity and summary consistency, not frame integrity,
    authenticity, numerical validity, or existence of outputs.
    """
    def error(code): return {'diagnostic_version':1,'ok':False,'code':code,'verification':'metadata_only'}
    try:
        p=Path(path)
        # Reject symlinks at every component and non-regular/hardlinked files.
        absolute=p.absolute()
        if any(q.is_symlink() or _reparse(q.lstat()) for q in (absolute,*absolute.parents)): return error('UNSAFE_MANIFEST')
        s=p.lstat()
        if not stat.S_ISREG(s.st_mode) or s.st_nlink!=1 or _reparse(s): return error('UNSAFE_MANIFEST')
        if s.st_size>MANIFEST_LIMIT: return error('MANIFEST_TOO_LARGE')
        with p.open('rb') as f: data=f.read(MANIFEST_LIMIT+1)
        if len(data)>MANIFEST_LIMIT: return error('MANIFEST_TOO_LARGE')
    except (OSError,ValueError,TypeError): return error('MANIFEST_READ_FAILED')
    try: d=json.loads(data.decode('utf-8'),object_pairs_hook=_unique,parse_constant=_reject_constant)
    except (UnicodeError,ValueError,RecursionError): return error('INVALID_JSON')
    try:
        if not isinstance(d,dict): return error('INVALID_MANIFEST')
        config=d['config']; run_id=d['run_id']; status=d['status']; rows=d['frames']; n=d['expected_frames']; q=d['qualification']; video=d['video']
        if not isinstance(config,dict) or config.get('contract') not in ('w0702-1','w0703-1','w0704-1'): return error('UNSUPPORTED_MANIFEST_CONTRACT')
        if not isinstance(run_id,str) or not _HASH.fullmatch(run_id): return error('INVALID_MANIFEST')
        identity=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        if identity!=run_id: return error('RUN_ID_MISMATCH')
        if status not in ('running','paused','failed','succeeded','cancelled','timed_out') or type(n)!=int or not 1<=n<=600 or config['timeline']['frame_count']!=n or not isinstance(rows,list) or len(rows)>n: return error('INVALID_MANIFEST')
        if config['format'] not in ('png','mp4') or config['scene_schema_version'] not in ('0.1','0.2'): return error('INVALID_MANIFEST')
        if not isinstance(q,dict) or q.get('engineering_use_qualified') is not False or q.get('precision_aperture_qualified') is not False or not isinstance(q.get('PHY-004'),str) or not q['PHY-004']: return error('QUALIFICATION_MISSING')
        for i,row in enumerate(rows):
            if type(row['index'])!=int or row['index']!=i or not isinstance(row['state'],dict) or not all(isinstance(row[k],str) and _HASH.fullmatch(row[k]) for k in ('file_sha256','pixel_sha256')): return error('INVALID_FRAME_RECORD')
        counts=[d[k] for k in ('rendered_this_invocation','reused_this_invocation')]
        if any(type(x)!=int or x<0 for x in counts) or sum(counts)!=len(rows): return error('INVALID_FRAME_COUNTS')
        if status=='succeeded' and len(rows)!=n: return error('INCOMPLETE_SUCCESS')
        if status=='succeeded' and config['format']=='mp4':
            if not isinstance(video,dict) or video.get('filename')!='animation.mp4' or not _HASH.fullmatch(video.get('sha256','')): return error('INVALID_VIDEO_RECORD')
        elif video is not None: return error('INVALID_VIDEO_RECORD')
        return {'diagnostic_version':1,'ok':True,'code':'MANIFEST_METADATA_VALID','verification':'metadata_only','run_id':run_id,'status':status,'expected_frames':n,'recorded_frames':len(rows),'rendered_frames':counts[0],'reused_frames':counts[1],'format':config['format'],'scene_schema_version':config['scene_schema_version'],'qualification':{'engineering_use_qualified':False,'precision_aperture_qualified':False,'PHY-004':q['PHY-004']},'output_files_verified':False}
    except (KeyError,TypeError,ValueError,AttributeError,RecursionError,OverflowError): return error('INVALID_MANIFEST')
