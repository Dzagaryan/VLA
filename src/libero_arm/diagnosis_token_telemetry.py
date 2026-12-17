"""Adapt the original LoRA to measured robot state while retaining its action tokens."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from diagnosis_data import OUT, TRAIN, VALID, robot_state, save_npz
from diagnosis_train import BATCH, SEED, UPDATES, models
from env import PiperTabletop, build, render_context
from rollout import sha
from train import ActionBatch

ROOT=OUT/'token-telemetry'
STATE_MASK_PROB=.10


class Demos(Dataset):
    def __init__(self,dataset,scenes):
        self.episodes=[]
        self.rows=[]
        self.hashes=set()
        for index in scenes:
            path=OUT/'data'/f'd{dataset+1}'/f'{index}.npz'
            with np.load(path) as demo:
                spec=json.loads(demo['spec'].item())
                frames=demo['frames']
                states=demo['states'].astype(np.float32)
                actions=demo['actions']
                self.hashes.update(demo['observations'].tolist())
                assert len(frames)==len(actions)==len(states)
                self.rows.extend((len(self.episodes),i) for i in range(len(frames)))
                self.episodes.append((frames,states,actions,spec['instruction']))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        episode,frame=self.rows[index]
        frames,states,actions,text=self.episodes[episode]
        return Image.fromarray(frames[frame]),text,actions[frame],states[frame]


class Conditioning(nn.Module):
    """Add a learned state vector at the last prompt position, with no change in sequence length."""
    def __init__(self,hidden_size,mean,scale):
        super().__init__()
        self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer('scale',torch.as_tensor(scale,dtype=torch.float32))
        self.project=nn.Linear(14,hidden_size,bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self,states):
        centered=((states-self.mean)/self.scale).clamp(-8,8)
        return self.project(centered)


def collator(processor,stats,model):
    tokens=ActionBatch(processor,stats,model.vocab_size,len(model.bins))

    def batch(rows):
        result=tokens([row[:3] for row in rows])
        result['states']=torch.from_numpy(np.stack([row[3] for row in rows]))
        return result

    return batch


def prefix(model,ids,pixels,delta,last):
    text=model.get_input_embeddings()(ids)
    state=torch.zeros_like(text)
    state[torch.arange(len(text),device=text.device),last]=delta.to(text.dtype)
    text=text+state
    vision=model.projector(model.vision_backbone(pixels))
    return torch.cat((text[:,:1],vision,text[:,1:]),dim=1),vision.shape[1]


def token_loss(model,condition,batch,mask):
    ids=batch['input_ids'].cuda()
    pixels=batch['pixel_values'].cuda().to(torch.bfloat16)
    labels=batch['labels'].cuda()
    valid=batch['attention_mask'].cuda()
    states=batch['states'].cuda()
    delta=condition(states)
    if mask is not None:
        delta=delta.masked_fill(mask[:,None],0)
    last=(labels!=-100).int().argmax(1)-1
    embeds,nvis=prefix(model,ids,pixels,delta,last)
    padding=torch.ones((len(ids),nvis),device='cuda',dtype=valid.dtype)
    attention=torch.cat((valid[:,:1],padding,valid[:,1:]),dim=1)
    ignored=labels.new_full((len(ids),nvis),-100)
    shifted=torch.cat((labels[:,:1],ignored,labels[:,1:]),dim=1)[:,1:]
    result=model.language_model.model(inputs_embeds=embeds,attention_mask=attention,
                                      use_cache=False,return_dict=True)
    supervise=shifted!=-100
    logits=model.language_model.lm_head(result.last_hidden_state[:,:-1][supervise])
    return nn.functional.cross_entropy(logits.float(),shifted[supervise])


@torch.inference_mode()
def validate(model,condition,loader,zero_state=False):
    model.eval()
    total=0.
    n=0
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for batch in loader:
            count=int(batch['labels'].ne(-100).sum())
            mask=torch.ones(len(batch['labels']),device='cuda',dtype=torch.bool) if zero_state else None
            total+=float(token_loss(model,condition,batch,mask))*count
            n+=count
    return total/n


def fit(dataset,smoke=False):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(3)
    path=ROOT/('smoke' if smoke else 'fitted')/f'd{dataset+1}'
    path.mkdir(parents=True,exist_ok=True)
    done=path/'trained.json'
    if done.exists():
        info=json.loads(done.read_text())
        assert info['adapter_sha256']==sha(path/'best'/'adapter_model.safetensors')
        assert info['state_sha256']==sha(path/'state.pt')
        return path
    train=Demos(dataset,TRAIN[:4] if smoke else TRAIN)
    val=Demos(dataset,VALID[:2] if smoke else VALID)
    assert not train.hashes.intersection(val.hashes)
    states=np.concatenate([ep[1] for ep in train.episodes])
    wrapped,processor,stats,cfg,parent=models(dataset,True)
    base=wrapped.get_base_model()
    batcher=collator(processor,stats,base)
    loader=DataLoader(train,batch_size=BATCH,shuffle=True,collate_fn=batcher,
                      generator=torch.Generator().manual_seed(SEED))
    valloader=DataLoader(val,batch_size=BATCH,collate_fn=batcher)
    torch.cuda.set_per_process_memory_fraction(.42)
    wrapped.cuda()
    wrapped.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    condition=Conditioning(base.get_input_embeddings().weight.shape[1],
                           states.mean(0),states.std(0).clip(.02)).cuda()
    parameters=[p for p in wrapped.parameters() if p.requires_grad]+list(condition.parameters())
    assert len(parameters)>1
    for p in parameters:
        p.data=p.data.float()
    optimizer=torch.optim.AdamW(parameters,lr=5e-5)
    masking=torch.Generator(device='cuda').manual_seed(SEED+1)
    initial=validate(base,condition,valloader)
    print('VALIDATION',dataset+1,0,initial,initial,flush=True)
    best=float('inf')
    results=[dict(step=0,val_ce=initial,val_ce_masked=initial,train_ce='')]
    limit=2 if smoke else UPDATES
    step=0
    running=0.
    while step<limit:
        wrapped.train()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            mask=torch.rand(len(batch['labels']),device='cuda',generator=masking)<STATE_MASK_PROB
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=token_loss(base,condition,batch,mask)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            optimizer.step()
            running+=float(loss.detach())
            step+=1
            if step%25==0:
                print('UPDATE',dataset+1,step,running/step,flush=True)
            if step%150==0 or step==limit:
                valid=validate(base,condition,valloader)
                masked=validate(base,condition,valloader,True)
                results.append(dict(step=step,val_ce=valid,val_ce_masked=masked,train_ce=running/step))
                print('VALIDATION',dataset+1,step,valid,masked,flush=True)
                if valid<best:
                    best=valid
                    wrapped.save_pretrained(path/'best')
                    torch.save(condition.state_dict(),path/'state.tmp')
                    (path/'state.tmp').replace(path/'state.pt')
                with (path/'loss.csv').open('w',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=results[0])
                    writer.writeheader()
                    writer.writerows(results)
                wrapped.train()
            if step==limit:
                break
    assert condition.project.weight.detach().abs().max()>0
    metadata=dict(dataset=dataset+1,train_samples=len(train),val_samples=len(val),steps=limit,
                  selected_step=min(results[1:],key=lambda row:row['val_ce'])['step'],
                  original=str(parent),original_sha256=sha(parent/'adapter_model.safetensors'),
                  adapter_sha256=sha(path/'best'/'adapter_model.safetensors'),
                  state_sha256=sha(path/'state.pt'),revision=cfg['revision'],stats=stats,
                  state_dropout=STATE_MASK_PROB,seed=SEED)
    done.with_suffix('.tmp').write_text(json.dumps(metadata,indent=2))
    done.with_suffix('.tmp').replace(done)
    return path


@torch.inference_mode()
def predict(model,proc,condition,images,states,prompt,stats,mask):
    prompt=f'In: What action should the robot take to {prompt.strip().lower()}?\nOut:'
    ids=proc.tokenizer(prompt,return_tensors='pt').input_ids.cuda()
    if ids[0,-1]!=29871:
        ids=torch.cat((ids,ids.new_tensor([[29871]])),dim=1)
    ids=ids.expand(len(images),-1)
    state=torch.as_tensor(np.asarray(states),device='cuda',dtype=torch.float32)
    pixels=proc.image_processor(images,return_tensors='pt')['pixel_values'].cuda().to(torch.bfloat16)
    terminal=torch.full((len(images),),ids.shape[1]-1,device='cuda',dtype=torch.long)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        state_delta=condition(state)
        if mask:
            state_delta.zero_()
        embeds,_=prefix(model,ids,pixels,state_delta,terminal)
        cache=None
        tokens=[]
        for _ in range(7):
            result=model.language_model.model(inputs_embeds=embeds,past_key_values=cache,
                                              use_cache=True,return_dict=True)
            action=model.language_model.lm_head(result.last_hidden_state[:,-1]).argmax(-1)
            tokens.append(action)
            cache=result.past_key_values
            embeds=model.get_input_embeddings()(action[:,None])
    tokens=torch.stack(tokens,dim=1).cpu().numpy()
    index=np.clip(model.vocab_size-1-tokens,0,len(model.bin_centers)-1)
    low=np.asarray(stats['q01'])
    width=np.asarray(stats['q99'])-low
    return low+(model.bin_centers[index]+1)*.5*width,tokens


def test(dataset,path,smoke=False):
    metadata=json.loads((path/'trained.json').read_text())
    wrapped,proc,stats,_,_=models(dataset,False,path/'best')
    model=wrapped.merge_and_unload().cuda().eval()
    state=torch.load(path/'state.pt',map_location='cpu',weights_only=True)
    condition=Conditioning(model.get_input_embeddings().weight.shape[1],state['mean'],state['scale'])
    condition.load_state_dict(state)
    condition.cuda().eval()
    sim=build(dataset)
    layouts=[('simple',OUT/'simple.json',88),('original',Path('design.json'),80)]
    with render_context(sim,144,256) as renderer:
        for layout,design,steps in layouts[:1] if smoke else layouts:
            specs=[spec for spec in json.loads(design.read_text()) if spec['dataset']==dataset]
            assert len(specs)==50
            if smoke:
                specs=specs[:2]
                steps=2
            for mask in (False,True):
                tag='masked' if mask else 'measured'
                dest=ROOT/('smoke-results' if smoke else 'trials')/f'{layout}-{tag}'
                dest.mkdir(parents=True,exist_ok=True)
                provenance=dict(metadata,sha256=metadata['adapter_sha256'],mask=mask,
                                design_sha256=sha(design),steps_per_episode=steps)
                meta=dest/f'model{dataset+1}.json'
                if meta.exists():
                    assert json.loads(meta.read_text())==provenance
                else:
                    meta.write_text(json.dumps(provenance,indent=2))
                pending=defaultdict(list)
                for spec in specs:
                    if not (dest/(spec['id']+'.npz')).exists():
                        pending[spec['instruction']].append(spec)
                for prompt,group in pending.items():
                    for offset in range(0,len(group),25):
                        scenes=[PiperTabletop(sim,s) for s in group[offset:offset+25]]
                        history=[]
                        for step in range(steps):
                            images=[scene.observe(renderer) for scene in scenes]
                            states=[robot_state(scene) for scene in scenes]
                            actions,tokens=predict(model,proc,condition,images,states,prompt,stats,mask)
                            for scene,action in zip(scenes,actions):
                                scene.step(action)
                            hashes=[hashlib.sha256(im.tobytes()).hexdigest() for im in images]
                            history.append((actions,tokens,states,hashes))
                        for i,scene in enumerate(scenes):
                            score=scene.finish()
                            save_npz(dest/(scene.spec['id']+'.npz'),spec=json.dumps(scene.spec),qpos=scene.trace,
                                     actions=[h[0][i] for h in history],tokens=[h[1][i] for h in history],
                                     states=[h[2][i] for h in history],observations=[h[3][i] for h in history],
                                     score=json.dumps(score),sha256=metadata['adapter_sha256'],
                                     state_sha256=metadata['state_sha256'],masked=mask)
                        print('EVAL',dataset+1,layout,tag,len(scenes),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',type=int,choices=(1,2,3))
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    fitted=fit(args.dataset-1,args.smoke)
    torch.cuda.empty_cache()
    test(args.dataset-1,fitted,args.smoke)
    print('TOKEN_TELEMETRY_COMPLETE',args.dataset,flush=True)
