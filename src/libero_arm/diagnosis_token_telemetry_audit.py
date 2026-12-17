"""Replay native telemetry trials and compare matched scenes under the plate criterion."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from diagnosis_audit import read_design, replay
from diagnosis_data import OUT
from diagnosis_plate import aggregate, read, score, write
from env import NAMES, R, build
from rollout import resolve, sha

ROOT=OUT/'token-telemetry'


def group(layout,mode,dataset):
    label=f'token-{layout}-{mode}'
    folder=ROOT/'trials'/f'{layout}-{mode}'
    prefix='adapt' if layout=='simple' else 'd'
    paths=sorted(folder.glob(f'{prefix}{dataset}_*.npz'))
    if len(paths)!=50:
        return label,dataset,[]
    info=json.loads((folder/f'model{dataset}.json').read_text())
    path=ROOT/'fitted'/f'd{dataset}'
    trained=json.loads((path/'trained.json').read_text())
    assert info['sha256']==trained['adapter_sha256']==sha(path/'best'/'adapter_model.safetensors')
    assert info['state_sha256']==trained['state_sha256']==sha(path/'state.pt')
    _,original_sha,_=resolve('selected',NAMES[dataset-1])
    assert trained['original_sha256']==original_sha
    assert info['design_sha256']==sha(OUT/'simple.json' if layout=='simple' else Path('design.json'))
    assert info['mask']==(mode=='masked')
    design=read_design()
    models={dataset-1:build(dataset-1)}
    records=[]
    for f in paths:
        with np.load(f) as a:
            assert a['state_sha256'].item()==info['state_sha256']
            assert a['masked'].item()==info['mask']
            assert a['states'].shape==(info['steps_per_episode'],14)
        records.append(replay(folder,f,label,design,models))
    return label,dataset,records


def comparisons(trials):
    groups={}
    for row in trials:
        groups.setdefault((row['condition'],int(row['dataset'])),[]).append(row)
    results=[]
    rng=np.random.default_rng(4131)
    for dataset in (1,2,3):
        for layout,control,initial in (('simple','simple-sim-lora','simple-selected'),
                                        ('original','original-sim-lora','../trials')):
            measured=f'token-{layout}-measured'
            for reference in (f'token-{layout}-masked',control,initial):
                a=groups.get((reference,dataset))
                b=groups.get((measured,dataset))
                if not a or not b:
                    continue
                a,b=(sorted(g,key=lambda r:r['scene']) for g in (a,b))
                assert [r['scene'] for r in a]==[r['scene'] for r in b] and len(a)==50
                indices=rng.integers(len(a),size=(10000,len(a)))
                row=dict(dataset=dataset,layout=layout,reference=reference,variant=measured,n=len(a))
                for kind,field,scale in [('mse_xy_mm2','sq_error_radial_mm2',.5),
                                          ('hit_pp','inside_plate',100.),
                                          ('settled_pp','settled_on_plate',100.)]:
                    difference=np.asarray([float(y[field])-float(x[field]) for x,y in zip(a,b)])*scale
                    ci=np.quantile(difference[indices].mean(axis=1),[.025,.975])
                    row.update({f'delta_{kind}':difference.mean(),f'low_{kind}':ci[0],
                                f'high_{kind}':ci[1]})
                results.append(row)
    return results


def check_same_starts():
    rows=[]
    for layout,prefix in (('simple','adapt'),('original','d')):
        measured=ROOT/'trials'/f'{layout}-measured'
        masked=ROOT/'trials'/f'{layout}-masked'
        for dataset in (1,2,3):
            paths=sorted(measured.glob(f'{prefix}{dataset}_*.npz'))
            if len(paths)!=50 or any(not (masked/f.name).is_file() for f in paths):
                continue
            differences=0
            for f in paths:
                with np.load(f) as a, np.load(masked/f.name) as b:
                    for key in ('sha256','state_sha256','spec'):
                        assert np.array_equal(a[key],b[key])
                    for key in ('qpos','states','observations'):
                        np.testing.assert_array_equal(a[key][0],b[key][0])
                    differences+=int(not np.array_equal(a['tokens'][0],b['tokens'][0]))
            rows.append(dict(layout=layout,dataset=dataset,n=len(paths),
                             first_token_sequences_changed=differences))
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--complete',action='store_true')
    options=parser.parse_args()
    jobs=[(layout,mode,dataset) for dataset in (1,2,3) for layout in ('simple','original')
          for mode in ('measured','masked')]
    episodes=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(group,*job) for job in jobs]
        for future in futures:
            condition,dataset,rows=future.result()
            print('REPLAYED' if rows else 'PENDING',condition,dataset,len(rows),flush=True)
            episodes.extend(rows)
    if options.complete:
        assert len(episodes)==600
    if not episodes:
        return
    write(ROOT/'episodes.csv',episodes)
    reference=read(OUT/'episodes.csv')
    all_rows=[score(row,R*1000.) for row in (*reference,*episodes)]
    names={'../trials','simple-selected','simple-sim-lora','original-sim-lora'}
    names.update(r['condition'] for r in episodes)
    scoped=[r for r in all_rows if r['condition'] in names]
    write(ROOT/'plate-episodes.csv',scoped)
    write(ROOT/'plate-summary.csv',aggregate(scoped))
    write(ROOT/'paired.csv',comparisons(scoped))
    starts=check_same_starts()
    if starts:
        write(ROOT/'initial-actions.csv',starts)
    if options.complete:
        assert len(starts)==6
        print('TOKEN_TELEMETRY_FULLY_VERIFIED',len(episodes),flush=True)


if __name__=='__main__':
    main()
