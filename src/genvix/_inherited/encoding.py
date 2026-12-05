"""Encode a verified sequential RGB cache; explicitly convert display-referred sRGB to BT.709."""
import json,subprocess,os
from pathlib import Path

def encode(cache,n,fps):
    root=Path(cache.root);tmp=root/'master.tmp.mp4';out=root/'master.mp4'
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-framerate',str(fps),'-i',str(root/'%06d.png'),'-frames:v',str(n),'-vf','format=gbrp,zscale=matrixin=gbr:transferin=iec61966-2-1:primariesin=709:rangein=full:matrix=709:transfer=709:primaries=709:range=limited,format=yuv420p','-c:v','libx264','-threads','2','-preset','fast','-crf','18','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-color_range','tv','-bsf:v','h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0','-movflags','+faststart',str(tmp)]
    subprocess.run(cmd,check=True);p=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_streams','-of','json',str(tmp)]))['streams'][0]
    assert int(p['nb_read_frames'])==n and (p['width'],p['height'])==(cache.config['width'],cache.config['height']) and p['r_frame_rate']==f'{fps}/1'
    assert all(p[k]=='bt709' for k in ('color_space','color_transfer','color_primaries')) and p['color_range']=='tv'
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(tmp),'-f','null','-'],check=True);os.replace(tmp,out);return p
