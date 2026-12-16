"""Rebuild common, causal 100/300/500 ms labels from the original synchronized telemetry."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
HORIZONS = (100, 300, 500)
NOUNS = ('fish','pig','corn','object')


def load_data(root):
    root=Path(root)
    scenes=json.loads((root/'index.json').read_text(encoding='utf-8'))
    manifest=[]
    keep=[]; features=[]; targets=[]; ids=[]; records=[]
    with np.load(root/'motion.npz') as arrays:
        for i,scene in enumerate(scenes):
            rows=scene['rows']
            t0=rows[0]['t_ns']
            time=np.array([r['t_ns']-t0 for r in rows],np.int64)
            assert np.all(np.diff(time)>0)
            valid=np.ones(len(time),bool)

            def signal(key,offset):
                a=arrays[f'{i}{key}']
                ticks=np.rint(a[:,0]*1e9).astype(np.int64)
                assert np.all(np.diff(ticks)>0)
                ts=time+offset*1_000_000
                j=np.searchsorted(ticks,ts,side='right')-1
                valid[:]&=(j>=0)&(ts<=ticks[-1])&(ts-ticks[j]<=20_000_000)
                return a[j.clip(min=0),1:]

            q=signal('joints',0)
            grip=signal('gripper',0)
            past=signal('joints',-100)
            convert=lambda angle:np.deg2rad(angle/1000)
            y=np.stack([np.column_stack((convert(signal('joints',h)-q),signal('gripper',h)))
                        for h in HORIZONS],axis=1)
            np.testing.assert_allclose(y[:,0],np.array([r['action'] for r in rows]),rtol=0,atol=1e-10)
            state=np.column_stack((convert(q),grip,convert(q-past)))
            for r,ok in zip(rows,valid):
                assert r['session']==scene['session'] and r['object'] in NOUNS[:3]
                assert 0<=r['t_ns']-r['secondary_t_ns']<=40_000_000
                manifest.append([r['session'],r['t_ns']])
                if ok:
                    keep.append(len(manifest)-1)
                    ids.append(i)
                    records.append(r)
            features.append(state[valid])
            targets.append(y[valid])
            assert valid.any()
    sessions=[s['session'] for s in scenes]
    assert len(set(sessions))==len(sessions)==89
    subjects=np.array([NOUNS.index(s['rows'][0]['object']) for s in scenes])
    folds=np.full(len(scenes),-1)
    for k in range(3):
        order=sorted(np.flatnonzero(subjects==k),key=lambda j:scenes[j]['rows'][0]['t_ns'])
        for fold,block in enumerate(np.array_split(order,5)):
            folds[block]=fold
    times=sorted((s['rows'][0]['t_ns'],s['rows'][-1]['t_ns']+500_000_000) for s in scenes)
    assert all(a[1]<b[0]-100_000_000 for a,b in zip(times,times[1:]))
    assert np.all(folds>=0)
    return dict(y=np.concatenate(targets),state=np.concatenate(features),keep=np.array(keep),
                sessions=np.array(sessions),subject=subjects,part=np.array([s['part'] for s in scenes]),
                fold=folds,ids=np.array(ids)),manifest,records


def write_native(data,records):
    """Use original split and row order. No image duplication."""
    from study import split_dir, RESULTS
    from evaluate import read_index
    src=split_dir('all-objects')
    dst=RESULTS/'horizon-500-data'
    dst.mkdir(exist_ok=True)
    by_key={(r['session'],r['t_ns']):i for i,r in enumerate(records)}
    used=[]
    for part in ('train','val','test'):
        rows=[]
        for r in read_index(src/(part+'.jsonl')):
            k=by_key.get((r['session'],r['t_ns']))
            if k is None:continue
            assert r==records[k] and data['part'][data['ids'][k]]==part
            rows.append(dict(r,action=data['y'][k,-1].tolist()))
            used.append(k)
        if part=='train':
            q=np.quantile([r['action'] for r in rows],[.01,.99],axis=0)
            stats={'real_arm':{'action':{'q01':q[0].tolist(),'q99':q[1].tolist()}}}
        path=dst/(part+'.jsonl')
        path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        print(part,len(rows),len({r['session'] for r in rows}))
    assert sorted(used)==list(range(len(records)))
    schema=json.loads((src/'schema.json').read_text())
    schema.update(horizon_ms=500)
    (dst/'schema.json').write_text(json.dumps(schema,indent=2))
    (dst/'dataset_statistics.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--native',action='store_true')
    parser.add_argument('--out',type=Path,default=Path('labels.npz'))
    args=parser.parse_args()
    d,manifest,rows=load_data(args.source)
    np.savez_compressed(args.out,**d)
    print('Aligned',len(rows),'/',len(manifest),'records',len(d['sessions']),'sessions')
    for fold in range(5):
        test=d['fold']==fold
        print(fold,np.bincount(d['subject'][test]),test[d['ids']].sum())
    if args.native:write_native(d,rows)
