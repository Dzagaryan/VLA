"""Generate teaching labels from kinematics for a separate continuous readout. Never called on the evaluation scenes."""
from planner import *
import time
if __name__=='__main__':
    dest=Path('teaching')
    dest.mkdir(exist_ok=True)
    t0=time.time()
    for ds in [0,2]:
        m=build(ds)
        for i in range(1000,1300):
            spec=table_design(ds,i)
            out=dest/f's{ds}_{i}.npy'
            if out.exists():continue
            try:
                r=route(m,spec)
            except ValueError:
                print('outside workspace',i)
                continue
            arr=np.array([np.r_[q,w] for phase,q,w,tol in r])
            with out.with_suffix('.tmp').open('wb') as f:np.save(f,arr)
            out.with_suffix('.tmp').replace(out)
            if i%20==0:print('labels',ds,i,round(time.time()-t0))
    print('LABELS_DONE')
