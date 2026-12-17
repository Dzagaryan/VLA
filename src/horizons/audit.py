"""Cross-check exported results directly against raw predictions and split assignments."""
from pathlib import Path
import numpy as np
import hashlib
from score import read
from layouts import layouts

def check():
    d=dict(np.load('labels.npz'))
    if Path('server_labels.npz').exists():
        with np.load('server_labels.npz') as remote:
            for k,x in d.items():np.testing.assert_array_equal(x,remote[k])
    group,layout=layouts('../grounding/centers.csv')
    assert len(set(group))==21
    for root,filename,split in [('', 'crossfit',d['fold']),('transfer/','transfer',d['subject']),
                                 ('layouts/','layouts',layout)]:
        pred=dict(np.load(filename+'.npz'))
        session=d['ids']
        y=d['y']
        for k in set(split):
            test=split[session]==k
            assert not set(session[test]) & set(session[~test])
            assert (pred['median'][test]==np.median(y[~test],axis=0)).all()
        w=1/np.bincount(session)[session]/89
        checked=0
        for r in read(root+'metrics.csv'):
            name=r['model']
            if name not in pred:continue
            j=[100,300,500].index(int(r['horizon']))
            e=np.abs(pred[name][:,j]-y[:,j])
            mae=e[:,6] if r['axis']=='grip_raw' else e[:,:6].mean(1)*1000
            np.testing.assert_allclose([w@mae,mae.mean()],[float(r[k]) for k in ('episode_mae','frame_mae')],atol=1.e-9)
            checked+=1
        assert checked>=60
        print(filename,checked,'metrics verified')
    assert len(read('directions.csv'))==5*(3*3*3*76+2*(9+6))
    assert len(read('probe_frames.csv'))==231
    for r in read('directional.csv'):
        sub=[a for a in read('directions.csv') if all(a[k]==r[k] for k in ('model','ms','group'))
             and a['prompt'] in ('fish','pig','corn')]
        assert sum(a['prompt']==a['closest'] for a in sub)==int(r['hits'])
        assert sum(a['closest']=='still' for a in sub)==int(r['abstained'])
    base=read('../study-all-objects/metrics.csv')
    trained=[r for r in read('native_training.csv') if r['loss']]
    assert len(trained)==282 and all(a['learning_rate']==b['learning_rate'] for a,b in zip(base,trained))
    assert len(read('native_episodes.csv'))==36
    for path in sorted(Path('.').glob('*.npz'))+[Path('native.jsonl')]:
        print(hashlib.sha256(path.read_bytes()).hexdigest(),path)
    print('AUDIT_OK')

if __name__=='__main__':check()
