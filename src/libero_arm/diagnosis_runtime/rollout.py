from env import *
import torch,hashlib,time,csv
from conditions import resolve,folder_for
from peft import PeftModel
from transformers import AutoModelForVision2Seq, AutoProcessor
from collections import defaultdict

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class Policy:
    def __init__(self,ds,condition='selected',experiment=None):
        """condition is base, ep<N>, step<N> or selected. experiment overrides the training run."""
        name=experiment or NAMES[ds]
        ckpt,sha256,run=resolve(condition,name)
        cfg=json.loads((PROJECT/'results'/run.name/'run_config.json').read_text())
        meta=json.loads((run/'adapter'/'schema.json').read_text())
        assert meta['horizon_ms']==100
        self.info=dict(adapter=str(ckpt) if ckpt else 'base',sha256=sha256,revision=cfg['revision'],
            schema=meta,condition=condition,experiment=name)
        print('MODEL',name,condition,sha256)
        opts=dict(trust_remote_code=True,revision=cfg['revision'])
        self.proc=AutoProcessor.from_pretrained(cfg['model'],**opts)
        base=AutoModelForVision2Seq.from_pretrained(cfg['model'],torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,**opts)
        model=base if ckpt is None else PeftModel.from_pretrained(base,ckpt).merge_and_unload()
        self.model=model.to('cuda').eval()
        # Every condition unnormalizes with the same train quantiles, so only the weights differ.
        self.model.norm_stats.update(json.loads((run/'adapter'/'dataset_statistics.json').read_text()))
        self.stats=self.model.get_action_stats('real_arm')
        self.info['stats']=self.stats
    @torch.inference_mode()
    def predict(self,images,prompt,compare=False):
        text=f'In: What action should the robot take to {prompt.strip().lower()}?\nOut:'
        p=self.proc
        model=self.model
        ids=p.tokenizer(text,return_tensors='pt').input_ids.cuda()
        if ids[0,-1]!=29871:ids=torch.cat([ids,ids.new_tensor([[29871]])],1)
        px=p.image_processor(images,return_tensors='pt')['pixel_values'].to('cuda',torch.bfloat16)
        n=len(images)
        emb=model.get_input_embeddings()(ids.expand(n,-1))
        vis=model.projector(model.vision_backbone(px))
        x=torch.cat([emb[:,:1],vis,emb[:,1:]],1)
        cache=None
        tokens=[]
        for i in range(7):
            out=model.language_model.model(inputs_embeds=x,past_key_values=cache,use_cache=True,return_dict=True)
            logits=model.language_model.lm_head(out.last_hidden_state[:, -1])
            t=logits.argmax(-1)
            tokens.append(t)
            cache=out.past_key_values
            x=model.get_input_embeddings()(t[:,None])
        tok=torch.stack(tokens,dim=1).cpu().numpy()
        idx=np.clip(model.vocab_size-1-tok,0,len(model.bin_centers)-1)
        hi,lo=np.array(self.stats['q99']),np.array(self.stats['q01'])
        actions=.5*(model.bin_centers[idx]+1)*(hi-lo)+lo
        assert np.isfinite(actions).all()
        if compare:
            ref=p(text,images[0],return_tensors='pt')
            assert torch.equal(px[:1],ref.pixel_values.to('cuda',torch.bfloat16))
            pred=model.predict_action(input_ids=ref.input_ids.cuda(),pixel_values=px[:1],unnorm_key='real_arm',do_sample=False)
            print('SINGLE vs BATCH',pred.round(5),actions[0].round(5),tok[0])
        return actions,tok

def main(ds,folder,design,steps,condition='selected',policy=None,experiment=None):
    torch.set_num_threads(3)
    specs=[s for s in json.load(open(design)) if s['dataset']==ds]
    path=Path(folder)
    path.mkdir(exist_ok=True)
    by_prompt=defaultdict(list)
    for s in specs:
        if not (path/(s['id']+'.npz')).exists():by_prompt[s['instruction']].append(s)
    if not by_prompt:return
    policy=policy or Policy(ds,condition,experiment)
    m=build(ds)
    info=dict(**policy.info,steps=steps,model_hash=sha(ROOT/'env.py'),inference_hash=sha(ROOT/'rollout.py'),design_hash=sha(Path(design)))
    provenance=path/f'model{ds+1}.json'
    if provenance.exists():assert info==json.loads(provenance.read_text())
    else:provenance.write_text(json.dumps(info,indent=2))
    t0=time.monotonic()
    with render_context(m,144,256) as renderer:
        for prompt,group in by_prompt.items():
            for offset in range(0,len(group),25):
                envs=[PiperTabletop(m,s) for s in group[offset:offset+25]]
                print('START',prompt,len(envs),envs[0].spec['id'])
                records=[]
                for step in range(steps):
                    images=[e.observe(renderer) for e in envs]
                    if step==0:images[0].save(path/(envs[0].spec['id']+'.png'))
                    actions,tok=policy.predict(images,prompt,step==0)
                    for e,a in zip(envs,actions):e.step(a)
                    records.append((actions,tok,[hashlib.sha256(im.tobytes()).hexdigest() for im in images]))
                    if step%10==0:print('step',step,'sec',round(time.monotonic()-t0,1),'lift',round(max(e.maxlift for e in envs)*1000,2),'grasped',sum(e.grasped for e in envs))
                for i,e in enumerate(envs):
                    score=e.finish()
                    dest=path/(e.spec['id']+'.npz')
                    with dest.with_suffix('.tmp').open('wb') as f:
                        np.savez_compressed(f,spec=json.dumps(e.spec),score=json.dumps(score),qpos=e.trace,
                            actions=[a[i] for a,t,h in records],tokens=[t[i] for a,t,h in records],observations=[h[i] for a,t,h in records],sha256=policy.info['sha256'])
                    dest.with_suffix('.tmp').replace(dest)
                    print('FINISH',e.spec['id'],round(score['distance_mm'],1),round(score['lift_mm'],1),score['success'])
    print('COMPLETE',ds)
if __name__=='__main__':
    a=sys.argv[1:]+['','design.json','80','selected',''][max(len(sys.argv)-2,0):]
    experiment=a[5] or None
    main(int(a[0]),a[1] or folder_for('trials',a[4],experiment),a[2],int(a[3]),a[4],None,experiment)
