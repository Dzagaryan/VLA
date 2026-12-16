"""Supplementary demonstration mode only. Converts Cartesian subgoals to feasible OpenVLA token windows."""
from env import *
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from functools import lru_cache

def solve(m,q0,pos,yaw):
    d=mj.MjData(m)
    goal=Rotation.from_euler('xyz',[np.pi,0,yaw+np.pi]).as_matrix()
    def f(q):
        d.qpos[:6]=q
        mj.mj_kinematics(m,d)
        b=d.body('link6')
        return np.r_[b.xpos-pos,.09*Rotation.from_matrix(goal.T@b.xmat.reshape(3,3)).as_rotvec()]
    lo,hi=m.jnt_range[:6].T
    res=least_squares(f,np.clip(q0,lo,hi),bounds=(lo,hi),max_nfev=60)
    if np.linalg.norm(res.fun)>.015:raise ValueError((res.fun,res.x,pos,yaw))
    return res.x

def table_design(ds,i):
    # Synthetic supplementary poses. Three objects remain present in D3.
    seed=9137+i
    rng=np.random.default_rng(seed)
    obj=ITEMS[i%3] if ds==2 else 'fish'
    original=next(s for s in json.load(open('design.json')) if s['dataset']==ds and s['object']==obj)
    x=rng.uniform(.386,.414)
    sign=1 if i%2==0 or ds==2 else -1
    y=-sign*rng.uniform(.118,.152)
    yaw=rng.uniform(-.24,.24)
    goal=[rng.uniform(.39,.415),sign*rng.uniform(.125,.151)]
    items={obj:[x,y,yaw]}
    if ds==2:
        for alt,xy in zip([k for k in ITEMS if k!=obj],[(.52,-.23),(.50,.005)]):items[alt]=[*xy,1.55]
    start=np.r_[np.deg2rad([-8*sign,68,-65,0,66,8*sign]),.032,-.032]
    return dict(id=f'guide{ds+1}_{i+1:03}',dataset=ds,object=obj,instruction=original['instruction'],
        start=start.tolist(),goal=goal,items=items,**({'source':[x,y]} if ds<2 else {}))

def route(m,s):
    obj=s['object']
    x,y,a=s['items'][obj]
    X,Y=s['goal']
    p=np.array([x,y])
    goal=np.array([X+.003,Y])
    z=DESK+(.008 if s['dataset']<2 else 0)+dict(fish=.024,pig=.03,corn=.019)[obj]
    lift=.052
    grasp=dict(fish=.037,pig=.043,corn=.033)[obj]
    timeline=[]
    q=np.array(s['start'][:6])
    for phase,xy,h,w,n,slack in [
        ('approach',p,.065,.065,25,.020),
        ('descend',p,-.003,.065,8,.004),
        ('grasp',p,-.003,grasp,4,.002),
        ('lift',p,lift,grasp,7,.003),
        ('carry',goal,lift,grasp,22,.004),
        ('lower',goal,.009,grasp,7,.002),
        ('release',goal,.009,.065,5,.002),
        ('retreat',goal,lift,.065,10,.015)]:
        za=z+.123+h+(.008 if phase in ('lower','release','retreat') and s['dataset']==2 else 0)
        end=solve(m,q,np.r_[xy,za],a)
        if not timeline:
            prev=end
            begin=q
        for j in range(1,n+1):
            t=j/n
            u=t*t*(3-2*t)
            if phase=='approach':
                q=begin+(end-begin)*u
            elif phase in ('grasp','release'):q=end
            else:
                point=before+(np.r_[xy,za]-before)*u
                q=solve(m,q,point,a)
            timeline.append((phase,q.copy(),w,slack))
        before=np.r_[xy,za]
    return timeline

if __name__=='__main__':
    for ds in [0,2]:
        m=build(ds)
        for i in range(6):
            cfg=table_design(ds,i)
            try:timeline=route(m,cfg)
            except ValueError as ex:print('unreachable',cfg['id'],ex);continue
            e=PiperTabletop(m,cfg)
            # Kinematic commissioning only. This branch never exports trajectories.
            for phase,q,w,slack in timeline:
                e.step(np.r_[q-e.d.qpos[:6],w*1e6])
            print(cfg['id'],cfg['object'],e.finish())
