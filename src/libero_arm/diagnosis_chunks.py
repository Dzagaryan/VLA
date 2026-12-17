"""Matched continuous action heads with two horizons and optional measured joint state."""
import argparse
from collections import defaultdict
import hashlib
import json

import numpy as np
from PIL import Image
import torch
from torch import nn

from diagnosis_data import OUT, TRAIN, VALID, TEST, STEPS, robot_state, save_npz
from env import PiperTabletop, build, render_context
from planner import table_design
from readout import encode
from rollout import Policy, sha


def extract(dataset,policy):
    output=OUT/'features'/f'd{dataset+1}.npz'
    output.parent.mkdir(exist_ok=True)
    if output.exists():
        with np.load(output) as cache:
            assert cache['adapter_sha256'].item()==policy.info['sha256']
            return dict(cache)
    grouped=defaultdict(list)
    for index in (*TRAIN,*VALID):
        with np.load(OUT/'data'/f'd{dataset+1}'/f'{index}.npz') as source:
            spec=json.loads(source['spec'].item())
            targets=source['target']
            for frame,state,step,h in zip(source['frames'],source['states'],source['steps'],source['observations']):
                assert hashlib.sha256(frame.tobytes()).hexdigest()==h
                future=targets[np.minimum(step+np.arange(10),STEPS-1)].copy()
                future[:,6]*=20
                grouped[spec['instruction']].append((frame,state,future,index,h))
    vectors=[]
    states=[]
    actions=[]
    indices=[]
    hashes=[]
    for prompt,rows in grouped.items():
        for offset in range(0,len(rows),24):
            frames,values,targets,ids,digests=zip(*rows[offset:offset+24])
            vectors.append(encode(policy,[Image.fromarray(frame) for frame in frames],prompt))
            states.extend(values)
            actions.extend(targets)
            indices.extend(ids)
            hashes.extend(digests)
            if offset%960==0:
                print('ENCODE',dataset+1,prompt,offset,len(rows),flush=True)
    result=dict(x=np.concatenate(vectors),states=np.array(states),y=np.array(actions),indices=np.array(indices),
                hashes=np.array(hashes),adapter_sha256=policy.info['sha256'])
    train=result['indices']<TRAIN.stop
    assert not set(result['hashes'][train]).intersection(result['hashes'][~train])
    save_npz(output,**result)
    return result


class Inputs:
    def __init__(self,x,state):
        self.center=x.mean(0)
        # One shared projection is fitted on training scenes and reused across the four heads.
        _,s,self.basis=torch.pca_lowrank(x-self.center,q=96,center=False,niter=3)
        self.scale=(s/(len(x)**.5)).clamp_min(.005)
        self.sm=state.mean(0)
        self.ss=state.std(0).clamp_min(.02)

    def convert(self,x,state,include_state):
        reduced=((x-self.center)@self.basis)/self.scale
        telemetry=((state-self.sm)/self.ss).clamp(-8,8)
        return torch.cat([reduced,telemetry if include_state else torch.zeros_like(telemetry)],dim=1)


def tensor(x):
    return torch.as_tensor(np.asarray(x),dtype=torch.float32,device='cuda')


def network(input_width):
    return nn.Sequential(nn.Linear(input_width,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),
                         nn.Linear(256,70)).cuda()


def fit(x,y,val_x,val_y,length):
    torch.manual_seed(32917)
    net=network(x.shape[1])
    train=y[:,:length]
    mean=train.mean(0)
    scale=train.std(0).clamp_min(.025)
    norm=(train-mean)/scale
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    best=float('inf')
    saved=None
    for epoch in range(80):
        for batch in torch.randperm(len(x),device='cuda').split(256):
            output=net(x[batch]).reshape(-1,10,7)[:,:length]
            loss=nn.functional.smooth_l1_loss(output,norm[batch])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred=net(val_x).reshape(-1,10,7)[:,:length]*scale+mean
            error=nn.functional.smooth_l1_loss((pred-mean)/scale,(val_y[:,:length]-mean)/scale).item()
            if error<best:
                best=error
                saved={k:v.detach().clone() for k,v in net.state_dict().items()}
                selected_epoch=epoch+1
    net.load_state_dict(saved)
    return net,mean,scale,best,selected_epoch


def rollout(dataset,policy,inputs,net,center,scale,length,include_state,execute,folder,checkpoint_sha):
    folder.mkdir(exist_ok=True)
    grouped=defaultdict(list)
    for index in TEST:
        spec=table_design(dataset,index)
        spec['id']=f'adapt{dataset+1}_{index:04}'
        path=folder/(spec['id']+'.npz')
        if path.is_file():
            with np.load(path) as previous:
                assert previous['head_sha256'].item()==checkpoint_sha
                assert previous['observation_every'].item()==execute
                assert json.loads(previous['spec'].item())==spec
            continue
        grouped[spec['instruction']].append(spec)
    model=build(dataset)
    net.eval()
    with render_context(model,144,256) as renderer, torch.inference_mode():
        for prompt,specs in grouped.items():
            for offset in range(0,len(specs),25):
                subset=specs[offset:offset+25]
                scenes=[PiperTabletop(model,spec) for spec in subset]
                actions=[]
                commands=[]
                observation_hashes=[]
                for step in range(0,STEPS,execute):
                    images=[scene.observe(renderer) for scene in scenes]
                    observation_hashes.append([hashlib.sha256(image.tobytes()).hexdigest() for image in images])
                    state=tensor([robot_state(scene) for scene in scenes])
                    vector=tensor(encode(policy,images,prompt))
                    x=inputs.convert(vector,state,include_state)
                    targets=(net(x).reshape(-1,10,7)[:,:length]*scale+center).cpu().numpy()
                    for i in range(min(execute,STEPS-step)):
                        command=targets[:,i,:].astype(float)
                        command[:,6]/=20
                        step_actions=np.array([np.r_[target[:6]-scene.d.qpos[:6],target[6]*1e6]
                                               for target,scene in zip(command,scenes)])
                        for scene,action in zip(scenes,step_actions):
                            scene.step(action)
                        actions.append(step_actions)
                        commands.append(command)
                for i,scene in enumerate(scenes):
                    score=scene.finish()
                    save_npz(folder/(scene.spec['id']+'.npz'),spec=json.dumps(scene.spec),qpos=scene.trace,
                             actions=np.array(actions)[:,i],trajectory=np.array(commands)[:,i],
                             observations=np.array(observation_hashes)[:,i],observation_every=execute,
                             score=json.dumps(score),sha256=policy.info['sha256'],head_sha256=checkpoint_sha)
                print('EVAL',dataset+1,folder.name,len(scenes),flush=True)


def run(dataset):
    torch.manual_seed(32917)
    torch.set_num_threads(3)
    policy=Policy(dataset)
    samples=extract(dataset,policy)
    train=samples['indices']<TRAIN.stop
    x=tensor(samples['x'])
    state=tensor(samples['states'])
    y=tensor(samples['y'])
    inputs=Inputs(x[train],state[train])
    heads=OUT/'heads'
    heads.mkdir(exist_ok=True)
    for state_flag in (False,True):
        vectors=inputs.convert(x,state,state_flag)
        for length in (1,10):
            stem=f'd{dataset+1}_h{length}_state{int(state_flag)}'
            saved=heads/(stem+'.pt')
            if saved.is_file():
                trained=torch.load(saved,map_location='cuda',weights_only=True)
                assert trained['adapter_sha256']==policy.info['sha256']
                assert trained['length']==length and trained['include_state']==state_flag
                net=network(vectors.shape[1])
                net.load_state_dict(trained['net'])
                center,scale=trained['center'],trained['scale']
                transform=Inputs.__new__(Inputs)
                vars(transform).update(trained['input_transform'])
            else:
                net,center,scale,loss,epoch=fit(vectors[train],y[train],vectors[~train],y[~train],length)
                transform=inputs
                temp=saved.with_suffix('.tmp')
                torch.save(dict(net=net.state_dict(), input_transform=vars(transform), center=center, scale=scale,
                                adapter_sha256=policy.info['sha256'],val_loss=loss,epoch=epoch,
                                train_scenes=list(TRAIN),val_scenes=list(VALID),eval_scenes=list(TEST),
                                length=length,include_state=state_flag),temp)
                temp.replace(saved)
            for execute in ((1,) if length==1 else (10,1)):
                folder=OUT/f'chunk-h{length}-r{execute}-state{int(state_flag)}'
                rollout(dataset,policy,transform,net,center,scale,length,state_flag,execute,folder,sha(saved))
    print('CHUNKS_COMPLETE',dataset+1,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',type=int,choices=(1,2,3))
    run(parser.parse_args().dataset-1)
