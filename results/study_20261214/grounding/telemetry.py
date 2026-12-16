from pathlib import Path
import numpy as np,json,csv
out=Path('prompts/grounding')
index=json.loads((out/'index.json').read_text())
arrays={}
for i,rec in enumerate(index):
    with open(Path(rec['folder'])/'motion.csv') as f:
        rows=list(csv.DictReader(f))
    t0=rec['rows'][0]['t_ns']
    keys=[('joints',[f'j{k}_mdeg' for k in range(1,7)]),('pose',['x_um','y_um','z_um','rx_mdeg','ry_mdeg','rz_mdeg']),('gripper',['grip_pos'])]
    for k,cols in keys:
        d={int(r[k+'_ts_ns']):[int(r[c]) for c in cols] for r in rows if int(r[k+'_ts_ns'])>0}
        arrays[str(i)+k]=np.array([[(t-t0)/1e9,*d[t]] for t in sorted(d)])
np.savez_compressed(out/'motion.npz',**arrays)
