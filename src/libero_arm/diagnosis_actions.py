"""Summarize low-motion commands on real data and simulator rollouts."""
import csv
import json
from pathlib import Path

import numpy as np


OUT=Path('diagnosis')
NEAR_ZERO_RAD=.001


def write(path,rows):
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def simulator():
    records=[]
    scopes=[
        ('original',Path('trials'),'d{dataset}_*.npz'),
        ('simplified',OUT/'simple-selected','adapt{dataset}_*.npz'),
    ]
    for layout,folder,pattern in scopes:
        for dataset in (1,2,3):
            paths=sorted(folder.glob(pattern.format(dataset=dataset)))
            assert len(paths)==50
            actions=[]
            for path in paths:
                with np.load(path) as trial:
                    actions.append(trial['actions'][:,:6])
            near_zero=np.max(np.abs(np.stack(actions)),axis=2)<NEAR_ZERO_RAD
            for i,step in enumerate(near_zero.T):
                records.append(dict(layout=layout,dataset=dataset,step=i,time_s=i/10,
                                    near_zero=int(step.sum()),n=len(step)))
    write(OUT/'inaction_by_step.csv',records)


def real_data():
    rows=[]
    for dataset,name in enumerate(('old-wrist','paired-both','all-objects'),1):
        for split in ('train','val','test'):
            path=Path(f'../results/study-splits-{name}/{split}.jsonl')
            with path.open() as stream:
                actions=np.asarray([json.loads(line)['action'][:6] for line in stream])
            magnitudes=np.abs(actions)
            near_zero=magnitudes.max(axis=1)<NEAR_ZERO_RAD
            row=dict(dataset=dataset,experiment=name,split=split,n=len(actions),
                     all_six_near_zero=int(near_zero.sum()),near_zero_pct=100*near_zero.sum()/len(actions),
                     over_10_mrad=int((magnitudes.max(axis=1)>.01).sum()))
            row.update({f'joint_{i+1}_near_zero_fraction':round(float(v),4)
                        for i,v in enumerate((magnitudes<NEAR_ZERO_RAD).mean(axis=0))})
            rows.append(row)
    write(OUT/'real_action_distribution.csv',rows)


if __name__=='__main__':
    simulator()
    real_data()
