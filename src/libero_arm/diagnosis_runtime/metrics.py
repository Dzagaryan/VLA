"""Audit model outputs, replay physics and tabulate distances and release status for every case."""
from env import *
import csv,hashlib,subprocess
from collections import Counter

COUNTS={'trials':50,'adapted':50,'gallery':120,'guided':18,'near':12}
FAMILIES=[('gallery','more',120),('adapted','adapt',50),('trials','d',50),('guided','guide',18),('near','near',12)]
def family(mode):
    """Base experiment, file prefix and episode count. A folder suffixed with -<condition> is a model variant."""
    for name,tag,count in FAMILIES:
        if mode==name or mode.startswith(name+'-'):return name,tag,count
    raise ValueError(mode)
def unpack(path):
    with np.load(path) as f:return dict(f)

def audit(m,path,info,head=None):
    a=unpack(path)
    spec=json.loads(str(a['spec']))
    key=spec['id'];ds=spec['dataset']
    assert key==path.stem and a['sha256'].item()==info['sha256']
    mode=path.parent.name
    group=family(mode)[0]
    acts=a['actions']
    if group=='trials':
        assert spec==design[key] and len(acts)==80
    if group in ('trials','guided','near'):
        # OpenVLA uses 256 bin edges, with 255 centers.
        centers=np.linspace(-1,1,256)
        idx=(32000-1-a['tokens']).clip(0,254)
        lo,hi=np.array(info['stats']['q01']),np.array(info['stats']['q99'])
        decoded=lo+.5*(hi-lo)*(1+(centers[idx]+centers[idx+1])/2)
        np.testing.assert_allclose(acts,decoded,atol=1.e-10)
        assert len(a['observations'])==len(acts)
    else:
        i=np.flatnonzero(head['held']==int(key.split('_')[-1])).item()
        np.testing.assert_array_equal(a['trajectory'],head['trajectories'][i])
        assert head['hashes'][i+len(head['indices'])]==a['observations'][0]
        np.testing.assert_allclose(acts[:,:6],a['trajectory'][:,:6]-a['qpos'][:len(acts)*5:5,:6])
        np.testing.assert_allclose(acts[:,6],a['trajectory'][:,6]*1e6)
    e=PiperTabletop(m,spec)
    for act in acts:
        if group in ('trials','guided','near'):mj.mj_forward(m,e.d)
        e.step(act)
    sc=e.finish()
    q=a['qpos']
    assert len(q)==len(acts)*5+36
    np.testing.assert_allclose(e.trace,q,atol=1.e-9,rtol=0)
    recorded=json.loads(str(a['score']))
    for k in sc:np.testing.assert_allclose(sc[k],recorded[k],atol=1.e-7)
    j=m.jnt_qposadr[m.joint(spec['object']).id]
    last=q[-1,j:j+3]
    err=np.linalg.norm(last[:2]-spec['goal'])*1000
    np.testing.assert_allclose(sc['distance_mm'],err)
    assert sc['success']==bool(err<8.5 and sc['plate_contact'] and sc['stable'] and sc['released'] and last[2]>DESK)
    return dict(mode=mode,dataset=ds+1,trial=key,object=spec['object'],steps=len(acts),
        target_x_mm=1000*spec['goal'][0],target_y_mm=1000*spec['goal'][1],**sc,
        dx_mm=last[0]*1000-1000*spec['goal'][0],dy_mm=last[1]*1000-1000*spec['goal'][1],
        displacement_mm=1000*np.linalg.norm(last[:2]-q[0,j:j+2]),angle_range_rad=np.linalg.norm(np.ptp(q[:,:6],axis=0)),
        adapter_sha256=info['sha256'],trajectory_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def write(file,rows):
    with open(file,'w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def summary(rows):
    avg=lambda k:float(np.mean([r[k] for r in rows]))
    count=lambda k:sum(int(r[k]) for r in rows)
    return dict(n=len(rows),hits=count('success'),accuracy_pct=100*avg('success'),
        mean_distance_mm=avg('distance_mm'),median_distance_mm=np.median([r['distance_mm'] for r in rows]),
        min_distance_mm=min(r['distance_mm'] for r in rows),
        mae_x_mm=np.mean([abs(r['dx_mm']) for r in rows]),mae_y_mm=np.mean([abs(r['dy_mm']) for r in rows]),
        two_finger_contact=count('grasped'),lift_over_20mm=sum(r['lift_mm']>20 for r in rows),
        touching_plate=count('plate_contact'),libero_on=count('libero_on'),stable=count('stable'),
        under_5pct_travel=sum(r['travel_pct']<5 and r['plate_contact'] and r['released'] and r['stable'] for r in rows),
        under_5pct_radius=sum(r['radius_pct']<5 and r['plate_contact'] and r['released'] and r['stable'] for r in rows))
def assess(mode):
    rows=[];sums=[]
    group,tag,count=family(mode)
    for ds in range(3):
        paths=sorted(Path(mode).glob(f'{tag}{ds+1}_*.npz'))
        assert paths or mode!=group,f'no episodes for {mode} dataset {ds+1}'
        if not paths:continue
        assert len(paths)==count,(mode,ds,len(paths))
        m=build(ds)
        source=next(p for p in (Path(mode),Path(group),Path('adapted')) if (p/f'model{ds+1}.json').is_file())
        info=json.load(open(source/f'model{ds+1}.json'))
        if group in ('adapted','gallery'):
            head=unpack(Path(mode)/f'head{ds+1}.npz')
            assert not set(head['indices']).intersection(head['held'])
            assert len(head['held'])==count
            if group=='gallery':
                with np.load(Path('adapted')/f'head{ds+1}.npz') as prev:
                    for k in ('x','y','indices','sha256'):np.testing.assert_array_equal(prev[k],head[k])
                    assert not set(head['held']).intersection(prev['held'])
        else:head=None
        part=[audit(m,p,info,head) for p in paths]
        assert len(set(r['trial'] for r in part))==count
        rows.extend(part)
        for obj in (['all']+ITEMS if ds==2 else ['all']):
            selected=[r for r in part if obj=='all' or obj==r['object']]
            agg=dict(mode=mode,dataset=ds+1,object=obj,**summary(selected))
            sums.append(agg)
            print('VERIFIED',mode,ds+1,obj,agg['hits'],agg['n'],round(agg['mean_distance_mm'],2),flush=True)
    write(mode+'/episodes.csv',rows)
    write(mode+'/summary.csv',sums)

if __name__=='__main__':
    design={s['id']:s for s in json.load(open('design.json'))}
    for mode in sys.argv[1:]:assess(mode)
