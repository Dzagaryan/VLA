"""Export just the first high-hand observation from each scene for a spatial probe."""
import json
import numpy as np
from cohort import HERE, NOUNS

root=HERE.parent/'prompts/grounding'
ordered=json.loads((HERE/'features/manifest.json').read_text())
assert ordered['nouns']==list(NOUNS)
index=json.loads((root/'index.json').read_text())
eligible={tuple((r['session'],r['t_ns'])) for r in map(json.loads,(root/'all-objects.jsonl').read_text().splitlines())}
ids=[]
x=[]
v=[]
for i,rec in enumerate(index):
    key=(rec['session'],rec['rows'][0]['t_ns'])
    if key not in eligible:continue
    ix=ordered['frames'].index(list(key))
    with np.load(HERE/'features'/f'{ix//8:04}.npz') as f:
        ids.append(i)
        x.append(f['vla'][ix%8])
        v.append(f['vision'][ix%8])
assert len(ids)==77
np.savez_compressed(HERE/'early.npz',ids=ids,vla=x,vision=v)
print('EARLY',len(ids))
