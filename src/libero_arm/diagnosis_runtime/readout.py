"""Adaptation experiment. One new continuous trajectory head per frozen project LoRA adapter.
During evaluation the head only receives the rendered initial image and task text.
"""
from rollout import *
from planner import table_design

@torch.inference_mode()
def encode(policy,imgs,prompt):
    model=policy.model
    text=f'In: What action should the robot take to {prompt.strip().lower()}?\nOut:'
    proc=policy.proc
    ids=proc.tokenizer(text,return_tensors='pt').input_ids.cuda()
    if ids[0,-1]!=29871:ids=torch.cat([ids,ids.new_tensor([[29871]])],1)
    px=proc.image_processor(imgs,return_tensors='pt')['pixel_values'].to('cuda',torch.bfloat16)
    emb=model.get_input_embeddings()(ids.expand(len(imgs),-1))
    vis=model.projector(model.vision_backbone(px))
    x=torch.cat([emb[:,:1],vis,emb[:,1:]],1)
    middle=[]
    def hook(layer,inputs,output):middle.append(output[0][:,-1].clone())
    handle=model.language_model.model.layers[15].register_forward_hook(hook)
    try:out=model.language_model.model(inputs_embeds=x,use_cache=False,return_dict=True)
    finally:handle.remove()
    def unit(v):return torch.nn.functional.normalize(v.float(),dim=-1)
    return torch.cat([unit(middle[0]),unit(out.last_hidden_state[:,-1])],dim=1).cpu().numpy()

def fit_and_predict(x,y,query):
    # Fixed hyperparameters. No test labels used to center, scale or fit the head.
    c=x.mean(0)
    x=x-c
    query=query-c
    norm=(x*x).sum(1)
    d=np.maximum(norm[:,None]+norm-2*x@x.T,0)
    scale=np.median(d)
    def kernel(z):
        d=np.maximum((z*z).sum(1)[:,None]+norm-2*z@x.T,0)
        return z@x.T/scale+np.exp(-d/scale)
    baseline=y.mean(0)
    weights=np.linalg.solve(kernel(x)+.035*np.eye(len(x)),(y-baseline).reshape(len(x),-1))
    return (kernel(query)@weights).reshape(len(query),*y.shape[1:])+baseline

def run(ds,supplement=False,condition='selected',policy=None,folder=None,experiment=None):
    torch.set_num_threads(3)
    policy=policy or Policy(ds,condition,experiment)
    path=Path(folder or folder_for('gallery' if supplement else 'adapted',condition,experiment))
    path.mkdir(exist_ok=True)
    provenance=path/f'model{ds+1}.json'
    if provenance.exists():assert policy.info==json.loads(provenance.read_text())
    else:provenance.write_text(json.dumps(policy.info,indent=2))
    m=build(ds)
    # D1 and D2 train on the same initial scenes. Their camera inputs and adapters differ.
    paths=sorted(Path('teaching').glob('s%d_*.npy'%(2 if ds==2 else 0)))
    teachers=[int(p.stem.split('_')[1]) for p in paths]
    assert len(teachers)>=270 and min(teachers)>=1000 and max(teachers)<1300
    hold=list(range(5000,5120)) if supplement else list(range(4000,4050))
    assert set(teachers).isdisjoint(hold)
    info={}
    for i in (hold if supplement else teachers+hold):
        spec=table_design(ds,i)
        spec.update(id=('more' if supplement else 'adapt')+f'{ds+1}_{i:04}')
        info[i]=spec
    features={}
    hashes={}
    with render_context(m,144,256) as renderer:
        for prompt in sorted(set(s['instruction'] for s in info.values())):
            keys=[i for i in info if info[i]['instruction']==prompt]
            for j in range(0,len(keys),16):
                batch=keys[j:j+16]
                imgs=[PiperTabletop(m,info[i]).observe(renderer) for i in batch]
                hashes.update({i:hashlib.sha256(im.tobytes()).hexdigest() for i,im in zip(batch,imgs)})
                hidden=encode(policy,imgs,prompt)
                features.update(zip(batch,hidden))
                print('prefixes',ds,len(features))
    if supplement:
        with np.load(Path('adapted')/f'head{ds+1}.npz') as saved:
            assert saved['sha256'].item()==policy.info['sha256']
            np.testing.assert_array_equal(saved['indices'],teachers)
            x,y=saved['x'],saved['y']
            hashes.update(zip(teachers,saved['hashes'][:len(teachers)]))
    else:
        x=np.array([features[i] for i in teachers],float)
        y=np.stack([np.load(p) for p in paths])
    assert not {hashes[i] for i in teachers}.intersection(hashes[i] for i in hold)
    q=np.array([features[i] for i in hold],float)
    traj=fit_and_predict(x,y,q)
    np.savez_compressed(path/f'head{ds+1}.npz',x=x,y=y,query=q,trajectories=traj,indices=teachers,held=hold,
                        hashes=[hashes[i] for i in teachers+hold],sha256=policy.info['sha256'])
    for i,targets in zip(hold,traj):
        e=PiperTabletop(m,info[i])
        acts=[]
        for t in targets:
            action=np.r_[t[:6]-e.d.qpos[:6],t[6]*1e6]
            e.step(action)
            acts.append(action)
        score=e.finish()
        file=path/(e.spec['id']+'.npz')
        np.savez_compressed(file,spec=json.dumps(e.spec),score=json.dumps(score),qpos=e.trace,sha256=policy.info['sha256'],
            mode='adapted',actions=acts,trajectory=targets,observations=[hashes[i]])
        print('FINISH',e.spec['id'],e.target,round(score['distance_mm'],1),round(score['lift_mm'],1),score['success'])
    print('ADAPTED_COMPLETE',ds)
if __name__=='__main__':
    run(int(sys.argv[1]),'--gallery' in sys.argv,sys.argv[-1] if sys.argv[-1] in ('base','selected') or sys.argv[-1].startswith('ep') else 'selected')
