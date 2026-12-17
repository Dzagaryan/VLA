from env import *
import csv

def design(seed=73519,n=50):
    rng=np.random.default_rng(seed)
    trials=[]
    for ds,name in enumerate(NAMES):
        splits=PROJECT/'results'/('study-splits-'+name)
        tests=list(map(json.loads,(splits/'test.jsonl').read_text().splitlines()))
        sources=json.loads((splits/'schema.json').read_text())['sources']
        starts={}
        for r in tests:
            if r['session'] in starts:continue
            category,s=r['session'].split('/')
            with open(Path(sources[category])/s/'motion.csv') as f:
                for line in csv.DictReader(f):
                    if int(line['joints_ts_ns'])>r['t_ns']:break
                    q=np.deg2rad([float(line['j%d_mdeg'%j])/1000 for j in range(1,7)])
                    z=float(line['z_um'])/1e6
                    w=np.clip(float(line['grip_pos'])/2e6,0,.035)
            starts[r['session']]=np.r_[q,w,-w] if z>.27 and abs(q[0])<1.10 else None
        pool=[s for s,q in starts.items() if q is not None]
        print(name,len(pool),pool[:1])
        for i in range(n):
            key=pool[i%len(pool)]
            q=starts[key].copy()
            q[:6]+=rng.normal(0,.022,6)
            item=ITEMS[i%3] if ds==2 else 'fish'
            prompt=next(r['instruction'] for r in tests if r['object']==item)
            cfg=dict(id=f'd{ds+1}_{i+1:03}',dataset=ds,object=item,instruction=prompt,start=q.tolist(),session=key)
            if ds<2:
                side=(-1 if i%2 else 1)
                cfg['goal']=[rng.uniform(.30,.43),side*rng.uniform(.135,.235)]
                cfg['source']=[rng.uniform(.30,.43),-side*rng.uniform(.135,.235)]
                cfg['items']={'fish':cfg['source']+[rng.uniform(-1.57,1.57)]}
            else:
                cfg['goal']=[rng.uniform(.32,.392),rng.uniform(.244,.306)]
                coords=[(rng.uniform(.26,.425),y+rng.uniform(-.014,.014)) for y in [-.262,-.092,.07]]
                rng.shuffle(coords)
                cfg['items']={k:[x,y,rng.uniform(-1.57,1.57)] for k,(x,y) in zip(ITEMS,coords)}
            trials.append(cfg)
    return trials

if __name__=='__main__':
    specs=design()
    for ds in [1,2,0]:
        m=build(ds,True)
        with render_context(m,540,960) as r:
            for n in range(2):
                e=PiperTabletop(m,specs[50*ds+n])
                print(e.spec['id'],e.d.body('link6').xpos-[0,0,DESK+.014],e.d.site('tips').xpos,e.initial,e.d.qpos[:8],e.spec['start'],e._check_success())
                for cam in ['report','side','wrist']:
                    r.update_scene(e.d,camera=cam)
                    if n==0:Image.fromarray(r.render()).save(f'{ds}{cam}.jpg',quality=93)
                print(e.finish())
    Path('design.json').write_text(json.dumps(specs,indent=2))
