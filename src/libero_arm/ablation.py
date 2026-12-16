"""Evaluate the adapted action readout with shuffled observations or inputs held at their mean."""
from metrics import *
from readout import fit_and_predict
from planner import table_design

def play(m,spec,targets):
    scene=PiperTabletop(m,spec)
    for t in targets:scene.step(np.r_[t[:6]-scene.d.qpos[:6],t[6]*1e6])
    score=scene.finish()
    return dict(**score,dx_mm=score['x_mm']-1000*spec['goal'][0],dy_mm=score['y_mm']-1000*spec['goal'][1])
if __name__=='__main__':
    rows=[]
    for ds in range(3):
        m=build(ds)
        data=unpack(f'adapted/head{ds+1}.npz')
        specs=[table_design(ds,int(i)) for i in data['held']]
        x,y,q=data['x'],data['y'],data['query']
        pred=fit_and_predict(x,y,q)
        np.testing.assert_allclose(pred,data['trajectories'],atol=1.e-10)
        # Reassign only within same target class and start side.
        perm=np.arange(len(q))
        labels=np.array([s['object']+str(np.sign(s['goal'][1])) for s in specs])
        for k in set(labels):
            a=np.flatnonzero(labels==k)
            perm[a]=np.roll(a,1)
        assert np.all(perm!=np.arange(len(q)))
        for mode,commands in [('shuffled',pred[perm]),('mean',np.broadcast_to(y.mean(0),pred.shape))]:
            scores=[play(m,s,t) for s,t in zip(specs,commands)]
            rows.append(dict(mode=mode,dataset=ds+1,**summary(scores)))
            print(rows[-1],flush=True)
    write('ablation.csv',rows)
