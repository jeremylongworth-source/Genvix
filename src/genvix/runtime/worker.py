"""Private per-frame process protocol. Trusted local jobs, NOT a security sandbox.

Only the parent owns production storage. The worker receives one bounded JSON job
and writes raw RGB and structured metadata to a disposable job directory.
"""
from dataclasses import asdict
from contextlib import contextmanager
from .recovery import registered_stage
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from .. import __version__
from .._workspace import ProductionError, check_file
from ..render import CameraView, RenderOptions, PreviewResult, _options, _vec, _render, MAX_OBJECTS
from ..render.backend import select_backend
from ..geometry import build_primitive
from ..effects import MAX_PARTICLES, MAX_VOXELS
from ..effects.composition import _Sample, MAX_EFFECTS

PROTOCOL = 'genvix-frame-job-1'
MAX_JOB_BYTES = 48 * 1024 * 1024
MAX_RESULT_BYTES = 256 * 1024

from .lifecycle import WorkerError, execute_worker, check_cancel, validate_controls


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json_bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError('duplicate JSON key')
        result[k] = v
    return result


def _bad_constant(_):
    raise ValueError('nonfinite JSON constant')


def _parse(data):
    return json.loads(data.decode('utf-8'), object_pairs_hook=_unique, parse_constant=_bad_constant)


def _fields(obj, names):
    if not isinstance(obj, dict) or set(obj) != set(names.split()):
        raise ValueError('unexpected protocol fields')
    return obj


def _read(path, limit):
    s = check_file(path)
    if s is None or s.st_size > limit:
        raise ValueError('missing or oversized protocol file')
    with path.open('rb') as f:
        b = f.read(limit + 1)
    if len(b) > limit:
        raise ValueError('oversized protocol file')
    return b


def _number(x, lo, hi):
    if type(x) not in (int, float) or not math.isfinite(x) or not lo <= x <= hi:
        raise ValueError('number outside protocol bounds')
    return float(x)


def _array(a):
    a = np.ascontiguousarray(a)
    b = a.tobytes()
    return {'dtype': a.dtype.str, 'shape': list(a.shape), 'sha256': _sha(b), 'data': base64.b64encode(b).decode('ascii')}


def _decode_array(obj, dtype, shape):
    _fields(obj, 'dtype shape sha256 data')
    if obj['dtype'] != np.dtype(dtype).str or not isinstance(obj['shape'], list) or any(type(x) is not int for x in obj['shape']) or tuple(obj['shape']) != tuple(shape):
        raise ValueError('array type or shape mismatch')
    size = math.prod(shape) * np.dtype(dtype).itemsize
    if size > MAX_JOB_BYTES or not isinstance(obj['data'], str) or len(obj['data']) != 4*((size+2)//3):
        raise ValueError('array size mismatch')
    b = base64.b64decode(obj['data'], validate=True)
    if len(b) != size or _sha(b) != obj['sha256']:
        raise ValueError('array fingerprint mismatch')
    return np.frombuffer(b, dtype=dtype).reshape(shape)


def _encode_effect(sample, identity):
    return {'kind':sample.kind, 'arrays':[_array(a) for a in sample.arrays], 'bounds':sample.bounds,
            'emissive':identity['emissive'], 'opacity_scale':identity['opacity_scale'], 'reference_density':identity['reference_density']}


def _decode_effect(row):
    _fields(row, 'kind arrays bounds emissive opacity_scale reference_density')
    kind = row['kind']; arrays = row['arrays']
    if not isinstance(arrays, list) or type(row['emissive']) is not bool:
        raise ValueError('invalid effect fields')
    opacity = _number(row['opacity_scale'], .01, 1)
    ref = _number(row['reference_density'], 1e-6, MAX_PARTICLES)
    if kind == 'particles':
        if len(arrays) != 3 or row['bounds'] != [] or opacity != .95 or ref != 1.:
            raise ValueError('invalid particle configuration')
        shape = arrays[0]['shape']
        if not isinstance(shape,list) or len(shape)!=2 or type(shape[0]) is not int or not 1 <= shape[0] <= MAX_PARTICLES or shape[1]!=3:
            raise ValueError('invalid particle count')
        n = shape[0]; a = (_decode_array(arrays[0],np.float32,(n,3)), _decode_array(arrays[1],np.float32,(n,)), _decode_array(arrays[2],np.uint8,(n,4)))
        if not np.isfinite(a[0]).all() or not np.isfinite(a[1]).all() or np.any(a[1]<=0):
            raise ValueError('invalid particle data')
        lo = (a[0]-3*a[1][:,None]).min(axis=0); hi = (a[0]+3*a[1][:,None]).max(axis=0); bounds=()
    elif kind in ('rgba_volume','density_volume'):
        if len(arrays)!=1 or row['emissive'] or (kind=='rgba_volume' and ref!=1.) or (kind=='density_volume' and opacity!=.95):
            raise ValueError('invalid volume configuration')
        shape=arrays[0]['shape']; ndim=4 if kind=='rgba_volume' else 3
        if not isinstance(shape,list) or len(shape)!=ndim or any(type(x) is not int or not 2<=x<=256 for x in shape[:3]) or math.prod(shape[:3])>MAX_VOXELS or (ndim==4 and shape[3]!=4):
            raise ValueError('invalid volume dimensions')
        a=(_decode_array(arrays[0],np.uint8 if ndim==4 else np.float32,shape),)
        if ndim==3 and (not np.isfinite(a[0]).all() or np.any(a[0]<0) or np.max(a[0])>MAX_PARTICLES):
            raise ValueError('invalid density data')
        if not isinstance(row['bounds'],list) or len(row['bounds'])!=3 or any(not isinstance(pair,list) or len(pair)!=2 for pair in row['bounds']):
            raise ValueError('invalid volume bounds')
        bounds=tuple(tuple(_number(x,-1e6,1e6) for x in pair) for pair in row['bounds']); lo,hi=np.asarray(bounds).T
    else:
        raise ValueError('unknown effect kind')
    if not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.max(np.abs([lo,hi]))>1e6 or np.any(hi<=lo):
        raise ValueError('invalid effect extent')
    return (_Sample(kind,a,bounds,tuple(map(float,lo)),tuple(map(float,hi)),{}), {'emissive':row['emissive'],'opacity_scale':opacity,'reference_density':ref})


def encode_job(prepared, options, framing, effects):
    doc, meshes, *_ = prepared
    # Geometry is declarative: rebuild canonical primitive meshes, not Python objects.
    objects=[]
    for obj, (_,tr,rot,color) in zip(doc['objects'],meshes,strict=True):
        geom={k:v if k=='type' else float(v) for k,v in obj['geometry'].items()}
        objects.append({'geometry':geom,'translation':tr.tolist(),'rotation':rot.tolist(),'color':color.tolist()})
    return _json_bytes({'protocol':PROTOCOL,'version':__version__,'options':asdict(options),'objects':objects,
                        'framing':None if framing is None else [framing[0].tolist(),float(framing[1])],
                        'effects':[_encode_effect(s,i) for s,i in effects]})


def decode_job(data):
    if len(data)>MAX_JOB_BYTES:
        raise ValueError('oversized job')
    job=_fields(_parse(data),'protocol version options objects framing effects')
    if job['protocol']!=PROTOCOL or job['version']!=__version__:
        raise ValueError('worker protocol/version mismatch')
    o=_fields(job['options'],'width height background camera light_intensity backend')
    c=_fields(o['camera'],'direction up projection')
    options=RenderOptions(o['width'],o['height'],o['background'],CameraView(**c),o['light_intensity'],o['backend'])
    bg,d,u=_options(options)
    select_backend(options.backend,production=True)
    if not isinstance(job['objects'],list) or not 1<=len(job['objects'])<=MAX_OBJECTS:
        raise ValueError('invalid object count')
    meshes=[]
    for row in job['objects']:
        _fields(row,'geometry translation rotation color')
        m=build_primitive(row['geometry'])
        if min(hi-lo for lo,hi in m.bounds)<1e-6: raise ValueError('primitive too small')
        tr=_vec(row['translation'],'translation',-1e6,1e6); color=_vec(row['color'],'color',0,1)
        rot=row['rotation']
        if isinstance(rot,list) and len(rot)==4:
            rot=np.asarray([_number(x,-1,1) for x in rot]);
            if abs(np.linalg.norm(rot)-1)>1e-8: raise ValueError('invalid unit quaternion')
        else: rot=_vec(rot,'rotation',-36000,36000)
        meshes.append((m,tr,rot,color))
    f=job['framing']
    if f is not None:
        if not isinstance(f,list) or len(f)!=2: raise ValueError('invalid framing')
        f=(_vec(f[0],'center',-3e6,3e6),_number(f[1],1e-6,3e6))
    if not isinstance(job['effects'],list) or len(job['effects'])>MAX_EFFECTS: raise ValueError('invalid effect count')
    effects=tuple(_decode_effect(row) for row in job['effects'])
    if sum(len(s.arrays[0]) for s,_ in effects if s.kind=='particles')>MAX_PARTICLES or sum(s.kind!='particles' for s,_ in effects)>1:
        raise ValueError('aggregate effect budget exceeded')
    return (None,meshes,bg,d,u),options,f,effects


def _command(root):
    return [sys.executable,'-B','-m','genvix.runtime.worker',str(root)]


@contextmanager
def _job_directory(workspace):
    if workspace is None:
        with tempfile.TemporaryDirectory(prefix='genvix-frame-') as tmp:
            yield Path(tmp)
    else:
        with registered_stage(workspace,'worker') as stage:
            yield stage


def isolated_frame(prepared, options, *, framing=None, effects=(), worker_timeout=None, cancellation=None, workspace=None):
    """One supervised disposable process per frame; deadline applies to the child."""
    worker_timeout=validate_controls(worker_timeout,cancellation)
    check_cancel(cancellation)
    data=encode_job(prepared,options,framing,effects)
    if len(data)>MAX_JOB_BYTES: raise WorkerError('WORKER_JOB_INVALID','job exceeds byte budget')
    with _job_directory(workspace) as root:
        (root/'job.json').write_bytes(data)
        proc=execute_worker(_command(root),timeout=worker_timeout,cancellation=cancellation)
        if proc.returncode:
            try:
                error=_fields(_parse(_read(root/'result.json',MAX_RESULT_BYTES)),'protocol job_sha256 status detail')
                if proc.returncode==2 and error['protocol']==PROTOCOL and error['job_sha256']==_sha(data) and error['status']=='error' and isinstance(error['detail'],str):
                    raise WorkerError('WORKER_RENDER_FAILED',error['detail'][:500])
            except WorkerError: raise
            except (ValueError,OSError,TypeError,KeyError): pass
            raise WorkerError('WORKER_EXIT',f'child exit status {proc.returncode}')
        try:
            meta=_fields(_parse(_read(root/'result.json',MAX_RESULT_BYTES)),'protocol job_sha256 status pid version backend vtk_version renderer_info pixel_sha256 package_path')
            _,cls=select_backend(options.backend,production=True)
            if (meta['protocol']!=PROTOCOL or meta['job_sha256']!=_sha(data) or meta['status']!='ok' or meta['version']!=__version__ or
                meta['package_path']!=str(Path(__file__).resolve()) or type(meta['pid']) is not int or meta['pid']!=proc.pid or meta['pid']==os.getpid() or meta['backend']!=cls or
                not isinstance(meta['vtk_version'],str) or not isinstance(meta['renderer_info'],str)):
                raise ValueError('worker result identity mismatch')
            size=options.width*options.height*3; raw=_read(root/'rgb.raw',size)
            if len(raw)!=size or _sha(raw)!=meta['pixel_sha256']: raise ValueError('worker pixel fingerprint mismatch')
            check_cancel(cancellation)
            return PreviewResult(np.frombuffer(raw,dtype=np.uint8).reshape(options.height,options.width,3),meta['pixel_sha256'],meta['backend'],meta['vtk_version'],meta['renderer_info'])
        except WorkerError: raise
        except (OSError,ValueError,TypeError,KeyError) as exc:
            raise WorkerError('WORKER_RESULT_INVALID',str(exc)[:500]) from exc


def main():
    if len(sys.argv)!=2: return 2
    root=Path(sys.argv[1]); job_hash=None
    try:
        data=_read(root/'job.json',MAX_JOB_BYTES); job_hash=_sha(data)
        prepared,options,framing,effects=decode_job(data)
        result=_render(prepared,options,framing=framing,effects=effects)
        raw=result.rgb.tobytes(); (root/'rgb.raw').write_bytes(raw)
        meta={'protocol':PROTOCOL,'job_sha256':job_hash,'status':'ok','pid':os.getpid(),'version':__version__,
              'backend':result.backend,'vtk_version':result.vtk_version,'renderer_info':result.renderer_info,'pixel_sha256':_sha(raw),'package_path':str(Path(__file__).resolve())}
        (root/'result.json').write_bytes(_json_bytes(meta)); return 0
    except Exception as exc:
        try: (root/'result.json').write_bytes(_json_bytes({'protocol':PROTOCOL,'job_sha256':job_hash,'status':'error','detail':f'{type(exc).__name__}: {str(exc)[:400]}'}))
        except OSError: pass
        return 2

if __name__=='__main__':
    raise SystemExit(main())
