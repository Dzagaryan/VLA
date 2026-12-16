"""Two supplementary modes. Neither set is included in the 150 primary trials."""
from rollout import *
from planner import route,table_design

class Corridor:
    def __init__(self,policy):
        self.p=policy
        self.vocab=policy.model.vocab_size
        lo,hi=np.array(policy.stats['q01']),np.array(policy.stats['q99'])
        self.grid=torch.tensor(lo+(policy.model.bin_centers[:,None]+1)*.5*(hi-lo),device='cuda')
        self.handle=policy.model.language_model.lm_head.register_forward_hook(self.filter)
    def prepare(self,envs,routes,j):
        self.windows=[]
        self.idx=0
        self.best=[]
        self.choice_count=[]
        self.target=[]
        for e,r in zip(envs,routes):
            phase,q,w,tol=r[j]
            prev=e.d.qpos[:6]
            self.target.append(np.r_[q-prev,w*1e6])
            self.windows.append(np.r_[np.full(6,tol),1500 if w>.05 else 650])
        self.t=torch.tensor(np.array(self.target),device='cuda')
        self.width=torch.tensor(np.array(self.windows),device='cuda')
    def filter(self,module,inputs,out):
        i=self.idx;self.idx+=1
        self.best.append(out.argmax(-1))
        errors=(self.t[:,i:i+1]-self.grid[None,:,i]).abs()
        allowed=errors<=torch.maximum(self.width[:,i:i+1],errors.amin(1,keepdim=True)+.0000001)
        self.choice_count.append(allowed.sum(-1))
        scores=out[:,self.vocab-len(self.grid):self.vocab]
        choice=scores.masked_fill(~allowed.flip(1),-torch.inf)
        result=torch.full_like(out,-torch.inf)
        result[:,self.vocab-len(self.grid):self.vocab]=choice
        return result

def run(ds,mode,count,first,condition='selected',experiment=None):
    torch.set_num_threads(3)
    policy=Policy(ds,condition,experiment)
    m=build(ds)
    guide=Corridor(policy) if mode=='guided' else None
    path=Path(folder_for(mode,condition,experiment))
    path.mkdir(exist_ok=True)
    record=dict(policy.info,mode=mode,scenes=count,first=first)
    provenance=path/f'model{ds+1}.json'
    if provenance.exists():assert json.loads(provenance.read_text())==record
    else:provenance.write_text(json.dumps(record,indent=2))
    data=defaultdict(list)
    for i in range(first,first+count):
        s=table_design(ds,i)
        if not guide:s['id']=s['id'].replace('guide','near')
        if (path/(s['id']+'.npz')).exists():continue
        r=route(m,s)
        if not guide:
            s['start']=np.r_[r[29+i%4][1],.032,-.032].tolist()
        data[s['instruction']].append((s,r))
    print(mode,ds,count,first,flush=True)
    with render_context(m,144,256) as renderer:
        for prompt,pairs in data.items():
            envs=[PiperTabletop(m,s) for s,r in pairs]
            routes=[r for s,r in pairs]
            records=[]
            print('START',prompt,len(envs))
            for j in range(len(routes[0]) if guide else 80):
                images=[e.observe(renderer) for e in envs]
                if guide:guide.prepare(envs,routes,j)
                actions,tokens=policy.predict(images,prompt)
                extra={}
                if guide:
                    assert guide.idx==7
                    extra=dict(reference=guide.target,windows=guide.windows,allowed=torch.stack(guide.choice_count,1).cpu().numpy(),
                               conditional_max=torch.stack(guide.best,1).cpu().numpy())
                for e,a in zip(envs,actions):e.step(a)
                records.append(dict(actions=actions,tokens=tokens,observations=[hashlib.sha256(im.tobytes()).hexdigest() for im in images],**extra))
                if j%15==0:print(mode,j,'grasp',sum(e.grasped for e in envs),'lift',round(max(e.maxlift for e in envs)*1000,1))
            for i,e in enumerate(envs):
                score=e.finish()
                file=path/(e.spec['id']+'.npz')
                temp=file.with_suffix('.tmp')
                with temp.open('wb') as f:
                    np.savez_compressed(f,spec=json.dumps(e.spec),score=json.dumps(score),qpos=e.trace,sha256=policy.info['sha256'],
                        mode=mode,**{k:[r[k][i] for r in records] for k in records[0]})
                temp.replace(file)
                print('FINISH',e.spec['id'],e.target,round(score['distance_mm'],1),round(score['lift_mm'],1),score['success'])
    if guide:guide.handle.remove()
    print('EXTRA_COMPLETE',ds,mode)

if __name__=='__main__':
    a=sys.argv[1:]+['selected',''][max(len(sys.argv)-5,0):]
    run(int(a[0]),a[1],int(a[2]),int(a[3]),a[4],a[5] or None)
