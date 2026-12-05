"""Single-writer verified frame cache. A cache is not a release-quality verdict."""
import hashlib,json,os,tempfile
from pathlib import Path
import numpy as np
from PIL import Image

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def canonical(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)
def atomic_json(path,obj):
    path=Path(path);fd,name=tempfile.mkstemp(dir=path.parent,suffix='.tmp')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:f.write(canonical(obj)+'\n')
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)
def verify_manifest(root,manifest):
    root=Path(root).resolve();entries={}
    for line in (root/manifest).read_text().splitlines():
        if not line.strip():continue
        h,n=line.split(maxsplit=1);n=n.lstrip('*');p=(root/n).resolve()
        if not p.is_relative_to(root) or p==root or n in entries or digest(p)!=h:raise ValueError(f'manifest mismatch: {n}')
        entries[n]=h
    if not entries:raise ValueError('empty manifest')
    return hashlib.sha256(canonical(entries).encode()).hexdigest(),len(entries)
class FrameCache:
    def __init__(self,root,config):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.config=config
        p=self.root/'config.json'
        if p.exists():
            if canonical(json.loads(p.read_text()))!=canonical(config):raise ValueError('cache configuration changed; choose new output')
        else:
            if any(self.root.iterdir()):raise ValueError('unregistered output directory')
            atomic_json(p,config)
    def paths(self,i):return self.root/f'{i:06d}.png',self.root/f'{i:06d}.json'
    def get(self,i,state):
        p,r=self.paths(i)
        try:
            row=json.loads(r.read_text());assert row['index']==i and canonical(row['state'])==canonical(state) and digest(p)==row['file_sha256']
            with Image.open(p) as im:
                assert im.mode=='RGB' and im.size==(self.config['width'],self.config['height']);a=np.array(im)
            assert hashlib.sha256(a.tobytes()).hexdigest()==row['raw_sha256'];return row
        except (OSError,ValueError,KeyError,AssertionError,TypeError):return None
    def put(self,i,state,array,metrics):
        a=np.asarray(array);assert a.dtype==np.uint8 and a.shape==(self.config['height'],self.config['width'],3)
        p,r=self.paths(i);tmp=p.with_suffix('.tmp.png');Image.fromarray(a).save(tmp,compress_level=1);os.replace(tmp,p)
        row=dict(index=i,state=state,metrics=metrics,file_sha256=digest(p),raw_sha256=hashlib.sha256(a.tobytes()).hexdigest());atomic_json(r,row);return row
