"""Registered local run staging. Caller MUST hold the run lock throughout.

Trust cooperative local writers, not hostile filesystems. A registered child stage
left by a dead supervisor is never reused or automatically removed: its process
might still be active. Unregistered/malformed/foreign entries fail closed.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import uuid
from .._workspace import ProductionError, check_file, replace_file, _directory

PROTOCOL = 'genvix-stage-1'
STAGE_NAME = re.compile(r'\.genvix-stage-[0-9a-f]{32}\Z')
RUN_NAME = re.compile(r'run-[0-9a-f]{64}\Z')
FRAME_NAME = re.compile(r'[0-9]{6}\.(?:png|json)\Z')
MAX_STAGES = 128
FILES = {'write': {'payload'}, 'worker': {'job.json', 'result.json', 'rgb.raw'},
         'encoder': {'animation.mp4'}}


def _target_allowed(target, n=600):
    return isinstance(target, str) and (target in ('config.json','manifest.json') or
        (FRAME_NAME.fullmatch(target) is not None and int(target[:6]) < n))


def _identity(run, stage, kind, target):
    if not RUN_NAME.fullmatch(run.name) or not STAGE_NAME.fullmatch(stage.name):
        raise ProductionError('invalid recovery stage identity')
    if kind not in FILES or (kind=='write' and not _target_allowed(target)) or (kind!='write' and target is not None):
        raise ProductionError('invalid recovery stage kind or target')
    return {'protocol':PROTOCOL,'run_id':run.name[4:],'stage':stage.name,'kind':kind,'target':target}


def _marker_bytes(data):
    return (json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('ascii')


def inspect_stage(run, stage, n=600):
    if stage.parent != run or not _directory(stage.lstat()):
        raise ProductionError('unsafe recovery stage: '+stage.name)
    marker=stage/'owner.json'
    s=check_file(marker)
    if s is None or s.st_size>1024:
        raise ProductionError('unregistered recovery stage: '+stage.name)
    raw=marker.read_bytes()
    try:
        data=json.loads(raw)
        if not isinstance(data,dict): raise ValueError('not an object')
        expected=_identity(run,stage,data['kind'],data['target'])
        if raw!=_marker_bytes(expected) or (data['kind']=='write' and not _target_allowed(data['target'],n)):
            raise ValueError('marker mismatch')
    except (ValueError,KeyError,TypeError,UnicodeError) as exc:
        raise ProductionError('invalid recovery registration: '+stage.name) from exc
    for p in stage.iterdir():
        if p.name not in FILES[data['kind']] | {'owner.json'}:
            raise ProductionError('foreign recovery entry: '+p.name)
        check_file(p)
    return expected


def _cleanup(run, stage, expected):
    if inspect_stage(run,stage)!=expected:
        raise ProductionError('recovery registration changed')
    # No recursive removal. Only protocol-owned regular files may be removed.
    for name in sorted(FILES[expected['kind']]):
        p=stage/name
        if check_file(p) is not None:
            p.unlink()
    (stage/'owner.json').unlink()
    stage.rmdir()


@contextmanager
def registered_stage(run, kind, target=None):
    run=Path(run)
    if sum(1 for p in run.iterdir() if STAGE_NAME.fullmatch(p.name))>=MAX_STAGES:
        raise ProductionError('recovery stage budget exceeded; manual review required')
    stage=run/('.genvix-stage-'+uuid.uuid4().hex)
    expected=_identity(run,stage,kind,target)
    stage.mkdir(mode=0o700)
    # Registration precedes all payload writes. A crash during registration or
    # marker removal is deliberately fail-closed, requiring manual review.
    with (stage/'owner.json').open('xb') as stream:
        stream.write(_marker_bytes(expected));stream.flush();os.fsync(stream.fileno())
    try:
        yield stage
    except BaseException as exc:
        # A supervised worker with known terminal status may be cleaned. Never
        # remove a possibly live child stage or a failed encoder stage.
        if kind=='write' or (kind=='worker' and getattr(exc,'code',None) in {
            'WORKER_TIMEOUT','WORKER_CANCELLED','WORKER_LAUNCH_FAILED','WORKER_EXIT',
            'WORKER_RENDER_FAILED','WORKER_RESULT_INVALID'}):
            _cleanup(run,stage,expected)
        raise
    else:
        _cleanup(run,stage,expected)


def atomic_run_file(path, writer):
    """Commit a registered supervisor-only write by same-volume replace."""
    path=Path(path);check_file(path)
    with registered_stage(path.parent,'write',path.name) as stage:
        payload=stage/'payload'
        with payload.open('xb') as stream:
            writer(stream);stream.flush();os.fsync(stream.fileno())
        replace_file(payload,path)


def scan_workspace(run, n):
    """Validate all entries before any cleanup. Return registered stages."""
    run=Path(run);stages=[]
    for p in sorted(run.iterdir()):
        if STAGE_NAME.fullmatch(p.name):
            stages.append((p,inspect_stage(run,p,n)))
            continue
        check_file(p)
        if p.name not in {'.lock','config.json','manifest.json','animation.mp4'} and not (
                FRAME_NAME.fullmatch(p.name) and int(p.name[:6])<n):
            raise ProductionError('foreign run entry: '+p.name)
    if len(stages)>MAX_STAGES:
        raise ProductionError('recovery stage budget exceeded; manual review required')
    return stages


def reconcile_workspace(run, stages, n):
    """Discard only registered supervisor-write staging; retain child stages."""
    result={'protocol':PROTOCOL,'discarded_writes':[],'retained_child_stages':[],
            'incomplete_frame_pairs':[]}
    for stage,data in stages:
        if data['kind']=='write':
            _cleanup(run,stage,data)
            result['discarded_writes'].append({'stage':stage.name,'target':data['target']})
        else:
            result['retained_child_stages'].append({'stage':stage.name,'kind':data['kind']})
    for i in range(n):
        if (run/f'{i:06d}.png').exists() != (run/f'{i:06d}.json').exists():
            result['incomplete_frame_pairs'].append(i)
    return result
