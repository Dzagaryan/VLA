"""Paired directional diagnostics. Run in the local grounding export directory."""
import csv
from geometry import np,json,idx,data,objects,labels,targets,picked,fk,m,uv,itertools,Path
perms=np.array(list(itertools.permutations(range(3))))
rng=np.random.default_rng(42)
def unit(v):
    return v/np.maximum(1e-10,np.linalg.norm(v,axis=-1,keepdims=True))

def parse(row):
    i=row['i']
    scene=idx[i]
    assert row['session']==scene['session'] and row['part']==scene['part']
    frame,=[r for r in scene['rows'] if r['t_ns']==row['t_ns']]
    assert frame['image']==row['image'] and frame['image_secondary']==row['secondary']
    t=(row['t_ns']-scene['rows'][0]['t_ns'])*1e-9
    a=data[i]
    j=np.searchsorted(a[:,0],t,side='right')-1
    assert 0<=t<1 and 0<=t-a[j,0]<=.020001
    q=np.deg2rad(a[j,1:7])
    pose=m[str(i)+'pose']
    def xyz(t):return np.array([np.interp(t,pose[:,0],c) for c in pose[:,1:4].T])/1000
    pos=xyz(t)
    true=xyz(t+.1)[:2]-pos[:2]
    action=np.array([row['pred'][k] for k in objects+['object']]+[frame['action']])
    vec=fk(q+action[:,:6])-fk(q[None,:])
    # The final vector is measured directly, independent of the forward map.
    delta=np.linalg.norm(vec[-1]-true)
    vec[-1]=true
    return dict(i=i,model=row['model'],part=row['part'],time=t,label=labels[i],origin=pos[:2],height=pos[2],
                pre=np.linalg.norm(pos-xyz(pose[0,0])),vec=vec,u=unit(targets[i]-pos[:2]),fkerr=delta,
                sha=row['pixels_sha256'],j1=action[:,0])

def angular(r,thresh=1):
    scores=unit(r['vec'])@r['u'].T
    good=np.linalg.norm(r['vec'],axis=1)>=thresh
    choice=np.where(good,scores.argmax(1),-1)
    return choice, scores

def sep(r):
    d=np.arccos(np.clip(r['u']@r['u'].T,-1,1))
    return np.rad2deg(d[np.triu_indices(3,1)]).min()

def stats(rows,name,thresh=1):
    c=np.array([angular(r,thresh)[0] for r in rows])
    truth=np.array([r['label'] for r in rows])
    # Exact randomization distribution, reshuffling noun labels within each scene.
    dist=np.ones(1)
    for choices in c:
        hist=np.bincount((perms==choices[:3]).sum(1),minlength=4)
        dist=np.convolve(dist,hist/6)
    hits=(c[:,:3]==np.arange(3))
    n=int(hits.sum())
    abstain=int((c[:,:3]<0).sum())
    # Compare predicted lateral motion for pairs widely separated horizontally.
    scores=[]
    for r in rows:
        counts=[np.sign((uv[r['i'],j,0]-uv[r['i'],k,0])*(r['vec'][j,1]-r['vec'][k,1]))
                if abs(r['vec'][j,1]-r['vec'][k,1])>=1 else 0
                for j,k in itertools.combinations(range(3),2)
                if abs(uv[r['i'],j,0]-uv[r['i'],k,0])>=40]
        scores.extend(counts)
    result=dict(group=name,scenes=len(c),threshold_mm=thresh,hits=n,attempts=3*len(c),
                abstained=abstain,correct_moving_pct=100*n/max(3*len(c)-abstain,1),
                permutation_expected=(3*len(c)-abstain)/3,p_one_sided=dist[n:].sum(),
                reference_hits=int((truth==c[:,4]).sum()),reference_still=int((c[:,4]<0).sum()),
                generic_hits=int((truth==c[:,3]).sum()),original_prompt_hits=int((truth==c[np.arange(len(c)),truth]).sum()),
                distinct_3=int(hits.all(1).sum()),right_order=scores.count(1),reverse_order=scores.count(-1),
                tied_order=scores.count(0))
    print(name,thresh,n,'/',3*len(c),'still',abstain,'p',round(result['p_one_sided'],4),'human',result['reference_hits'],
          'generic',result['generic_hits'],'orig',result['original_prompt_hits'],'order',result['right_order'],result['reverse_order'],result['tied_order'])
    return result

def write(file,rows):
    with open(file,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def perturb(rows):
    """Sensitivity to 40 mm perturbations, not a sampling confidence interval."""
    t=targets[[r['i'] for r in rows]]
    p=np.array([r['origin'] for r in rows])
    v=np.array([r['vec'][:3] for r in rows])
    error=np.random.default_rng(42).uniform(-np.pi,np.pi,(4000,len(rows),3))
    direction=unit(t[None]+40*np.stack([np.cos(error),np.sin(error)],-1)-p[None,:,None,:])
    choice=(v[None]@direction.swapaxes(-1,-2)).argmax(-1)
    scores=np.sum((choice==np.arange(3))&(np.linalg.norm(v,axis=-1)>=1),axis=(1,2))
    return np.percentile(scores,[2.5,50,97.5])

def load(paths):
    rows=[parse(json.loads(line)) for file in paths for line in Path(file).read_text().splitlines()]
    assert len({(r['i'],r['time']) for r in rows})==len(rows)
    first=sorted([r for r in rows if r['time']==0],key=lambda r:r['i'])
    assert len(first)==77 and [r['i'] for r in first[:17]]==[i for i in range(18) if i!=11]
    return rows,first

def evaluate(paths,label):
    rows,first=load(paths)
    out=[]
    for r in rows:
        ids,score=angular(r)
        if r['time']==0 and r['i']<18:
            print(r['i'],ids, 'length',np.linalg.norm(r['vec'],axis=1).round(1),'angles',
                  np.rad2deg(np.arctan2(r['vec'][:,1],r['vec'][:,0])).round().astype(int),'sep',round(sep(r)))
        for j,k in enumerate(objects+['object','human']):
            out.append(dict(id=r['i'],model=r['model'],part=r['part'],session=idx[r['i']]['session'],
                            demo=objects[r['label']],prompt=k,seconds=r['time'],height_mm=r['height'],
                            prior_motion_mm=r['pre'],x_mm=r['origin'][0],y_mm=r['origin'][1],
                            dx_mm=r['vec'][j,0],dy_mm=r['vec'][j,1],j1_mrad=r['j1'][j]*1000,angle_separation_deg=sep(r),
                            closest=objects[ids[j]] if ids[j]>=0 else 'still',image_sha256=r['sha']))
    write(label+'-directions.csv',out)
    test=first[:9]; held=first[:17]
    print('Target perturbation test, 40 mm, percentiles 2.5/50/97.5',perturb(test))
    metrics=[]
    for name,group in [('test',test),('val',held[9:]),('test+val',held),('train',first[17:]),('all',first)]:
        metrics.append(stats(group,name))
        if name in ('test','test+val','all'):
            metrics.extend(stats(group,name,th) for th in [0.5,2])
            metrics.append(stats([r for r in group if sep(r)>=30],name+'_30deg'))
            metrics.append(stats([r for r in group if r['pre']<=50],name+'_50mm'))
    test_frames=[r for r in rows if r['i']<9]
    verified=[]
    for i in range(9):
        strong=[r for r in test_frames if r['i']==i and np.linalg.norm(r['vec'][4])>=5
                and angular(r)[0][4]==r['label']]
        if strong:verified.append(min(strong,key=lambda r:r['time']))
    metrics.append(stats(verified,'test_directed'))
    write(label+'-directed.csv',[dict(id=r['i'],session=idx[r['i']]['session'],time=r['time'],
        demonstration=objects[r['label']],**{k:objects[n] if n>=0 else 'still'
        for k,n in zip(objects+['object'],angular(r)[0][:4])}) for r in verified])
    write(label+'-summary.csv',metrics)
    for group in [test_frames,verified]:
        print('J1 constant within scene',sum(np.ptp(r['j1'][:3])==0 for r in group),'of',len(group),
              'number of scenes with different nonzero choices',
              sum(len(set(angular(r)[0][:3])-{-1})>1 for r in group))
    for r in verified:
        print('Directed',r['i'],r['time'],objects[r['label']],angular(r)[0].tolist())
    print('delta FK vs measured test median, max',np.median([r['fkerr'] for r in test]),max(r['fkerr'] for r in test))
    return rows,first

if __name__=='__main__':
    a,_=evaluate(['all-objects.jsonl'],'all-objects')
    early=[r for r in a if r['i']<9]
    training=np.array([r['action'][0] for s in idx if s['part']=='train' for r in s['rows']])
    edges=np.linspace(*np.quantile(training,[.01,.99]),256)
    zero=np.digitize(0,edges)
    center=edges[zero-1:zero+1].mean()
    full=Path('../study-all-objects/eval_test_all_checkpoint-282_frames.csv')
    with full.open() as stream:
        lut={(r['session'],r['image']):float(r['pred_J1_rad']) for r in csv.DictReader(stream)}
    for line in Path('all-objects.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['i']<9:
            assert np.isclose(lut[r['session'],r['image']],r['pred'][objects[labels[r['i']]]][0])
    print('J1 zero bin center, train count, test predictions, first-second named predictions, human >10mrad',
          center,np.sum(np.digitize(training,edges)==zero),sum(np.isclose(v,center) for v in lut.values()),
          np.isclose([r['j1'][:3] for r in early],center).sum(),sum(abs(r['j1'][4])>.01 for r in early))
    print('Median test target error mm',np.median(np.linalg.norm(targets[np.arange(9),labels[:9]]-picked[:9,7:9],axis=1)))
    if all(Path('holdout-'+k+'.jsonl').is_file() for k in objects):
        h,_=evaluate(['holdout-'+k+'.jsonl' for k in objects],'holdout')
        assert sorted((r['i'],r['sha']) for r in a)==sorted((r['i'],r['sha']) for r in h)
        assert all(r['model']=='holdout-'+objects[r['label']] for r in h)
