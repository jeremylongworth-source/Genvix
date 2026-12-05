"""Bounded external encoding, never bundles FFmpeg."""
import json, shutil, subprocess, hashlib
from pathlib import Path
from fractions import Fraction

class MediaError(ValueError): pass

def _call(args, timeout=120):
    try:
        p=subprocess.run(args,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,timeout=timeout,text=True)
    except (OSError,subprocess.SubprocessError) as e:
        raise MediaError(f'external media operation failed: {Path(args[0]).name}: {str(e)[:300]}') from e
    return p.stdout

def _hash(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def encoder_capabilities():
    paths={n:shutil.which(n) for n in ('ffmpeg','ffprobe')}
    if not all(paths.values()): raise MediaError('separately installed ffmpeg and ffprobe required')
    ff=paths['ffmpeg']; fp=paths['ffprobe']
    filters=_call([ff,'-hide_banner','-filters'],15)
    encoders=_call([ff,'-hide_banner','-encoders'],15)
    bsfs=_call([ff,'-hide_banner','-bsfs'],15)
    for name,content in [('zscale',filters),('libx264',encoders),('h264_metadata',bsfs)]:
        if not any(name in line.split() for line in content.splitlines()): raise MediaError('missing encoder capability: '+name)
    return {'ffmpeg':ff,'ffprobe':fp,'ffmpeg_version':_call([ff,'-version'],15).splitlines()[0], 'ffprobe_version':_call([fp,'-version'],15).splitlines()[0], 'ffmpeg_sha256':_hash(ff),'ffprobe_sha256':_hash(fp)}

def encode_frames(root, dest, *, width,height,fps,count,capabilities):
    """Internal use only: caller validates cache and holds its lock."""
    if width%2 or height%2: raise MediaError('H.264 yuv420p requires even dimensions')
    ff=capabilities['ffmpeg'];fp=capabilities['ffprobe']
    if _hash(ff)!=capabilities['ffmpeg_sha256'] or _hash(fp)!=capabilities['ffprobe_sha256']: raise MediaError('encoder identity changed')
    cmd=[ff,'-nostdin','-hide_banner','-loglevel','error','-n','-framerate',str(fps),'-start_number','0','-i',str(root/'%06d.png'),'-frames:v',str(count),'-vf','format=gbrp,zscale=matrixin=gbr:transferin=iec61966-2-1:primariesin=709:rangein=full:matrix=709:transfer=709:primaries=709:range=limited,format=yuv420p','-c:v','libx264','-threads','2','-preset','fast','-crf','18','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-color_range','tv','-bsf:v','h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0','-movflags','+faststart',str(dest)]
    _call(cmd,600)
    streams=json.loads(_call([fp,'-v','error','-count_frames','-show_streams','-of','json',str(dest)]))['streams']
    if len(streams)!=1: raise MediaError('expected exactly one video stream')
    p=streams[0]
    if (p.get('codec_name')!='h264' or p.get('pix_fmt')!='yuv420p' or int(p.get('nb_read_frames',-1))!=count or (p.get('width'),p.get('height'))!=(width,height) or Fraction(p.get('r_frame_rate','0'))!=fps or Fraction(p.get('avg_frame_rate','0'))!=fps or Fraction(p.get('duration_ts',0))*Fraction(p.get('time_base','0'))!=Fraction(count,fps) or any(p.get(k)!='bt709' for k in ('color_space','color_transfer','color_primaries')) or p.get('color_range')!='tv'):
        raise MediaError('encoded output does not satisfy frame, duration or colour contract')
    _call([ff,'-nostdin','-v','error','-xerror','-i',str(dest),'-f','null','-'],600)
    return p
