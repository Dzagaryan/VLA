import numpy as np,json
idx=json.load(open('index.json'))
m=np.load('motion.npz')
def motion(i):
    j,p,g=[m[str(i)+k] for k in ['joints','pose','gripper']]
    t=j[:,0]
    return np.column_stack([t,j[:,1:]/1000,*[np.interp(t,p[:,0],c)/1000 for c in p[:,1:].T],np.interp(t,g[:,0],g[:,1])/1000])

import itertools
from pathlib import Path
objects=['fish','pig','corn']
uv=np.loadtxt('centers.csv',skiprows=1,delimiter=',')[:,1:].reshape(-1,3,2)
assert len(idx)==len(uv)==89
labels=np.array([objects.index(r['rows'][0]['object']) for r in idx])
data=[motion(i) for i in range(len(idx))]
def features(q):
    # Fit the rotation about the base separately. Remaining planar arm and wrist rotations.
    q1,q2,q3,q4,q5,q6=q.T
    z=np.ones_like(q1)
    return np.column_stack([z,np.cos(q1),np.sin(q1),np.cos(q2),np.sin(q2),np.cos(q3),np.sin(q3),
         *[f(q1)*g(a) for a in (q2,q2+q3,q2-q3) for f in (np.sin,np.cos) for g in (np.sin,np.cos)],
         *[f(q1)*g(q2+q3)*h for f in (np.sin,np.cos) for g in (np.sin,np.cos)
           for h in (np.cos(q5),np.sin(q5),np.sin(q4)*np.sin(q5),np.cos(q4)*np.sin(q5),np.cos(q4)*np.cos(q5),np.sin(q4)*np.cos(q5))],
         *[f(q1)*g(q4)*h(q5) for f in (np.sin,np.cos) for g in (np.sin,np.cos) for h in (np.sin,np.cos)]])
def fit_fk():
    a=np.concatenate([x[::8] for x in data[18:]])
    design=features(np.deg2rad(a[:,1:7]))
    w=np.linalg.solve(design.T@design+.001*np.eye(design.shape[1]),design.T@a[:,7:9])
    return lambda q: features(q)@w
fk=fit_fk()
def grasp(a):
    # Earliest dip to table, stop before later release at plate.
    low=np.flatnonzero(a[:,9]<190)
    if not len(low):return a[a[:,9].argmin()]
    z=a[low[0]:,9]
    end=np.flatnonzero(z-np.minimum.accumulate(z)>30)
    stop=low[0]+end[0] if len(end) else len(a)
    return a[low[0]+a[low[0]:stop,9].argmin()]
picked=np.array([grasp(a) for a in data])
def project(p):
    u,v=p.T
    return np.column_stack([u*0+1,(u-200)/100,(v-110)/50,((u-200)/100)*((v-110)/50),((v-110)/50)**2])
def calibrate():
    train=np.array([i for i in range(18,89) if data[i][np.argmin(abs(data[i][:,0])),9]>=280])
    src=uv[train,labels[train]]
    w=np.linalg.lstsq(project(src),picked[train,7:9],rcond=None)[0]
    return (project(uv.reshape(-1,2))@w).reshape(-1,3,2)
targets=calibrate()
if __name__=='__main__':
    a=np.concatenate(data[:18])
    print("FK position error mm",np.percentile(np.linalg.norm(fk(np.deg2rad(a[:,1:7]))-a[:,7:9],axis=1),[50,90,95,99]))
    errors=targets[np.arange(89),labels]-picked[:,7:9]
    for i in range(18):
        print(i,targets[i,labels[i]].round(),picked[i,7:10].round(),np.linalg.norm(errors[i]).round())
    print(np.percentile(np.linalg.norm(errors[18:],axis=1),[50,90]))
