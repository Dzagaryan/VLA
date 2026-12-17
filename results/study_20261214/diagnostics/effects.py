import csv
from collections import defaultdict
import numpy as np
from pathlib import Path
from study import RESULTS,PROJECT,read_json,split_dir
from evaluate import read_index
from observations import write
from sys import argv

def csv_rows(file):
    with Path(file).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))

# In a local export, metrics and split indexes are siblings of diagnostics.
export = Path(__file__).resolve().parent.parent
if (export / 'study-splits-paired-both').is_dir():
    PROJECT = RESULTS = export
    def split_dir(name):
        return export / ('study-splits-' + name)

names=['study-paired-both','control-lr5e5','control-mask']
train_bad='paired/session_20261212_153735'
test_bad='paired/session_20261212_153656'
def subsets(part,s):
    yield part,np.ones(len(s),dtype=bool)
    if part in ('train','test'):
        bad=(s== (train_bad if part=='train' else test_bad))
        assert bad.sum()==(211 if part=='train' else 254)
        yield part+'_other',~bad
        yield part+'_flagged',bad
def token_scores(name,e):
    raw={}
    for part in ('train','val','test'):
        with np.load(f'scores/{name}-{e}-{part}.npz') as f:
            a=f['values'].astype(float); s=f['sessions']; t=f['temps']
            src=list(read_index(split_dir('paired-both')/(part+'.jsonl')))
            assert np.array_equal(f['times'],[r['t_ns'] for r in src]) and list(s)==[r['session'] for r in src]
            assert a.shape==(len(s),8,4+len(t)) and np.isfinite(a).all()
            assert abs(a[:,:,3].mean()-f['logged'])<.015
            for key,mask in subsets(part,s):
                raw[key]=(a[mask],s[mask])
    # Tune confidence on validation labels only. The predicted token is unchanged by a positive temperature.
    temps=raw['val'][0][:,:,4:].mean((0,1))
    best=temps.argmin()
    out=[]
    for part,(a,sids) in raw.items():
        for axis,sel in [('all',slice(0,8)),('actions',slice(0,7)),('joints',slice(0,6)),('grip',slice(6,7)),('eos',slice(7,8))]:
            x=a[:,sel,:]
            correct=x[:,:,0]==x[:,:,1]
            conf=x[:,:,2]; ce=x[:,:,3]
            wrong=~correct
            out.append(dict(model=name,epoch=e,split=part,axis=axis,frames=len(sids),episodes=len(set(sids)),
                         ce=ce.mean(),accuracy_pct=100*correct.mean(),confidence_pct=100*conf.mean(),
                         mean_wrong_conf_pct=100*conf[wrong].mean() if wrong.any() else None,
                         ce_wrong=ce[wrong].mean() if wrong.any() else None,
                         ce_correct=ce[correct].mean() if correct.any() else None,
                         high_conf_error_pct=100*((conf>.9)&wrong).mean(),
                         val_temperature=t[best],calibrated_ce=x[:,:,4+best].mean(),
                         balanced_ce=np.mean([ce[sids==k].mean() for k in sorted(set(sids))])))
    return out
def greedy(name,e):
    if name.startswith('study-'):
        v=name.split('-')[-1]
        path=PROJECT/'camera20/predictions'/f'{v}-{e}.jsonl'
        if not path.exists():
            path=PROJECT/'predictions'/path.name
    else:path=Path(f'scores/{name}-{e}.jsonl')
    rows=list(read_index(path))
    expected=[(k,r) for k in ['test','val'] for r in read_index(split_dir('paired-both')/f'{k}.jsonl')]
    assert len(rows)==len(expected)==1039
    for r,(part,sample) in zip(rows,expected):
        assert r['split']==part and r['target']==sample['action'] and r['t_ns']==sample['t_ns'] and r['session']==sample['session']
    metrics=[]; ep=[]
    for part in ['val','test','pooled']:
        rr=[r for r in rows if r['split']==part or part=='pooled']
        ss=np.array([r['session'] for r in rr])
        errs=np.abs(np.array([r['target'] for r in rr])-np.array([r['pred'] for r in rr]))
        groups=list(subsets(part,ss))
        if part=='pooled':groups.append(('pooled_other',ss!=test_bad))
        for key,mask in groups:
            a=errs[mask]; ids=ss[mask]
            frames=np.column_stack([a[:,:6].mean(1)*1000,a[:,6]])
            per_session=np.array([frames[ids==s].mean(0) for s in sorted(set(ids))])
            if key=='pooled':
                for sid,(j,g) in zip(sorted(set(ids)),per_session):
                    ep.append(dict(model=name,epoch=e,split=next(r['split'] for r in rr if r['session']==sid),session=sid,
                                   joint_mrad=j,grip_raw=g,frames=int((ids==sid).sum())))
            metrics.append(dict(model=name,epoch=e,split=key,frames=len(ids),episodes=len(set(ids)),
                         joint_mrad=per_session[:,0].mean(),grip_raw=per_session[:,1].mean(),
                         frame_joint_mrad=frames[:,0].mean(),frame_grip_raw=frames[:,1].mean()))
    return metrics,ep
if __name__=='__main__':
    if 'tokens' in argv:
        vals=[r for name in names for e in [1,2,3] for r in token_scores(name,e)]
        write('tokens.csv',vals)
        for v in vals:
            if v['axis']=='all' and v['split'] in ['train','test','val','test_other']:
                print(v['model'],v['epoch'],v['split'],*[round(v[k],3) for k in ['ce','balanced_ce','val_temperature','calibrated_ce']])
    if 'actions' in argv:
        vals,eps=[],[]
        for name in [*names,'study-paired-wrist']:
            for e in [1,2,3]:
                a,b=greedy(name,e);vals.extend(a);eps.extend(b)
                for r in a:
                    if r['split'] in ['val','test','test_other']:
                        print(name,e,r['split'],round(r['joint_mrad'],2),round(r['grip_raw']))
        write('actions.csv',vals)
        write('episode_mae.csv',eps)
