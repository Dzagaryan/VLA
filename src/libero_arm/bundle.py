"""Verify the transferred data and build the presentation and reproducibility archives."""
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
import numpy as np
from gallery_page import assemble,read,write,get

SRC=Path(__file__).resolve().parent
MODES={'trials':50,'adapted':50,'gallery':120,'near':12,'guided':18}

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class LocalLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.files=set()
        self.anchors=set()
        self.ids=set()
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k=='id':self.ids.add(v)
            if k in ['href','src','poster']:
                if v.startswith('#'):self.anchors.add(v[1:])
                else:self.files.add(v)

def verify_data():
    source=Path('../study_20261214/study/epochs')
    rows=read(str(source) if source.with_suffix('.csv').is_file() else 'adapters')
    refs=[r for r in rows if r['experiment'] in {'old-wrist','paired-both','all-objects'} and r['selected']=='True']
    assert len(refs)==3
    write('adapters',refs)
    models={}
    for i,name in enumerate(('old-wrist','paired-both','all-objects'),1):
        m=json.loads(Path(f'trials/model{i}.json').read_text())
        ref,=[r for r in refs if r['experiment']==name]
        assert ref['sha256']==m['sha256'] and m['adapter'].endswith('/checkpoint-'+ref['checkpoint'])
        assert m['model_hash']==digest(SRC/'env.py') and m['inference_hash']==digest(SRC/'rollout.py')
        assert m['design_hash']==digest('design.json')
        models[str(i)]=m
    splits=[]
    for mode,n in MODES.items():
        eps=read(mode+'/episodes')
        assert len(eps)==len({r['trial'] for r in eps})==3*n
        for r in eps:
            file=Path(mode)/(r['trial']+'.npz')
            assert r['adapter_sha256']==models[r['dataset']]['sha256']
            assert r['trajectory_sha256']==digest(file),file
            d=np.hypot(float(r['dx_mm']),float(r['dy_mm']))
            assert abs(d-float(r['distance_mm']))<1e-8 and abs(d/1.7-float(r['error_pct']))<1e-8
            if mode in ('trials','adapted'):
                assert (d<8.5)==(r['success']=='True')
        for i in [1,2,3]:
            part=[r for r in eps if int(r['dataset'])==i]
            s=get(mode,i)
            assert len(part)==n==int(s['n'])
            assert sum(r['success']=='True' for r in part)==int(s['hits'])
            assert abs(np.mean([float(r['distance_mm']) for r in part])-float(s['mean_distance_mm']))<1e-8
            numeric=sum(float(r['error_pct'])<5 for r in part)
            splits.append(dict(mode=mode,dataset=i,n=n,under_5pct_diameter=numeric,hits_released_stable_on_plate=s['hits'],
                mean_distance_mm=s['mean_distance_mm'],mae_x_mm=s['mae_x_mm'],mae_y_mm=s['mae_y_mm']))
        print('VERIFIED',mode,len(eps))
    write('criteria',splits)
    for i in (1,2,3):
        with np.load(f'adapted/head{i}.npz') as a, np.load(f'gallery/head{i}.npz') as b:
            for field in ('x','y','indices','sha256'):np.testing.assert_array_equal(a[field],b[field])
            assert len(a['indices'])==300
            assert a['sha256'].item()==models[str(i)]['sha256']
            train=set(a['hashes'][:300])
            test=set(a['hashes'][300:])
            extra=set(b['hashes'][300:])
            assert not (train & test or train & extra or test & extra)
            assert (len(test),len(extra))==(50,120)
    assert 'VERIFIED_ALL' in Path('verify.log').read_text()

def pack(name,members):
    def arc(p):
        return p.name if p.is_absolute() else p.as_posix()
    members=sorted(set(members),key=arc)
    assert len(members)==len(set(map(arc,members)))
    checks={arc(p):digest(p) for p in members}
    out=Path(name+'.zip')
    tmp=out.with_suffix('.tmp')
    with ZipFile(tmp,'w') as archive:
        for p in members:
            method=ZIP_STORED if p.suffix in ('.mp4','.jpg','.npz','.png','.pdf') else ZIP_DEFLATED
            archive.write(p,arc(p),compress_type=method)
        archive.writestr('SHA256SUMS.txt',''.join(f'{v}  {k}\n' for k,v in checks.items()))
    with ZipFile(tmp) as archive:
        assert archive.testzip() is None
        for k,v in checks.items():assert hashlib.sha256(archive.read(k)).hexdigest()==v
    tmp.replace(out)
    print(out,len(members)+1,round(out.stat().st_size/1e6,1),'MB')
    return out

if __name__=='__main__':
    verify_data()
    clips=assemble()
    links=LocalLinks()
    links.feed(Path('index.html').read_text(encoding='utf8'))
    assert links.anchors<=links.ids
    assert len([p for p in links.files if p.endswith('.mp4')])==28
    assert all(Path(p).is_file() for p in links.files)
    common=[Path(p) for p in ['adapters.csv','criteria.csv','clips.csv','video_audit.csv','ablation.csv']]
    common += [Path(mode)/file for mode in MODES for file in ('episodes.csv','summary.csv')]
    media=[Path(p) for p in links.files]+[Path('index.html'),SRC/'README.md']
    raw=[Path('design.json')]+list(Path('.').glob('*.log'))
    raw += [p for mode in MODES for p in Path(mode).iterdir() if p.suffix in ('.json','.npz','.png')]
    raw += [p for p in SRC.iterdir() if p.suffix in ('.py','.sh','.bddl','.md')]
    outputs=[pack('PiPER_OpenVLA',common+media),pack('trajectories',common+raw)]
    Path('SHA256SUMS.txt').write_text(''.join(f'{digest(p)}  {p}\n' for p in outputs),encoding='utf8')
