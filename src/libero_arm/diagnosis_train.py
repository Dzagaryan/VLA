"""Continue the original token policy's LoRA training on synthetic demonstrations."""
import argparse
import csv
import gc
import json
import random

import numpy as np
from PIL import Image
from peft import PeftModel
import torch
from torch.utils.data import Dataset, DataLoader

from diagnosis_data import OUT, TRAIN, VALID
from env import PROJECT
from rollout import Policy, AutoModelForVision2Seq, AutoProcessor, main as rollout, resolve, sha
from train import ActionBatch

UPDATES=600
BATCH=8
SEED=4131


class SimDemos(Dataset):
    def __init__(self,dataset,indices):
        self.episodes=[]
        self.rows=[]
        seen=set()
        for index in indices:
            path=OUT/'data'/f'd{dataset+1}'/f'{index}.npz'
            with np.load(path) as demo:
                spec=json.loads(demo['spec'].item())
                frames=demo['frames']
                actions=demo['actions'].copy()
                hashes=demo['observations'].tolist()
                assert len(frames)==len(actions)==len(hashes)
                assert index not in range(4000,4050)
                self.rows.extend((len(self.episodes),i) for i in range(len(actions)))
                self.episodes.append((frames,actions,spec['instruction']))
                seen.update(hashes)
        self.image_hashes=seen

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        episode,frame=self.rows[index]
        frames,actions,text=self.episodes[episode]
        return Image.fromarray(frames[frame]),text,actions[frame]


def evaluate(model,loader):
    model.eval()
    total=0.
    count=0
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        for batch in loader:
            labels=batch['labels']
            n=labels.ne(-100).sum().item()
            total+=float(model(**{k:v.cuda() for k,v in batch.items()}).loss)*n
            count+=n
    return total/count


def models(dataset,trainable,adapter=None):
    original,_,run=resolve('selected',('old-wrist','paired-both','all-objects')[dataset])
    cfg=json.loads((PROJECT/'results'/run.name/'run_config.json').read_text())
    opts=dict(trust_remote_code=True,revision=cfg['revision'])
    proc=AutoProcessor.from_pretrained(cfg['model'],**opts)
    base=AutoModelForVision2Seq.from_pretrained(cfg['model'],torch_dtype=torch.bfloat16,
                                               low_cpu_mem_usage=True,**opts)
    model=PeftModel.from_pretrained(base,adapter or original,is_trainable=trainable)
    stats=json.loads((run/'adapter'/'dataset_statistics.json').read_text())['real_arm']['action']
    return model,proc,stats,cfg,original


def fit(dataset,smoke=False):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(3)
    path=OUT/('smoke' if smoke else 'sim-lora')/f'd{dataset+1}'
    path.mkdir(parents=True,exist_ok=True)
    if (path/'training_done.json').is_file():
        return path/'best'
    train=SimDemos(dataset,TRAIN[:4] if smoke else TRAIN)
    val=SimDemos(dataset,VALID[:2] if smoke else VALID)
    assert not train.image_hashes.intersection(val.image_hashes)
    model,proc,stats,cfg,original=models(dataset,True)
    base=model.get_base_model()
    collate=ActionBatch(proc,stats,base.vocab_size,len(base.bins))
    # Sequence and optimizer settings match across scene variants.
    order=torch.Generator().manual_seed(SEED)
    loader=DataLoader(train,batch_size=BATCH,shuffle=True,collate_fn=collate,generator=order)
    valloader=DataLoader(val,batch_size=BATCH,collate_fn=collate)
    if smoke:
        torch.cuda.set_per_process_memory_fraction(.28)
    model.cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    base.config.text_config.use_cache=False
    trainable=[p for p in model.parameters() if p.requires_grad]
    assert trainable
    for p in trainable:
        p.data=p.data.float()
    opt=torch.optim.AdamW(trainable,lr=5e-5)
    before=evaluate(model,valloader)
    print('VALIDATION',dataset+1,0,before,flush=True)
    best=float('inf')
    results=[dict(step=0,val_ce=before,train_ce='')]
    step=0
    total=0.
    limit=2 if smoke else UPDATES
    while step<limit:
        model.train()
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=model(**{k:v.cuda() for k,v in batch.items()}).loss
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
            opt.step()
            step+=1
            total+=float(loss.detach())
            if step%25==0:
                print('UPDATE',dataset+1,step,total/step,flush=True)
            if step in (150,300,450,limit):
                ce=evaluate(model,valloader)
                print('VALIDATION',dataset+1,step,ce,flush=True)
                results.append(dict(step=step,val_ce=ce,train_ce=total/step))
                if ce<best:
                    best=ce
                    model.save_pretrained(path/'best')
                with (path/'loss.csv').open('w',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=results[0])
                    writer.writeheader()
                    writer.writerows(results)
                model.train()
            if step>=limit:
                break
    metadata=dict(dataset=dataset+1,train_scenes=len(train.episodes),val_scenes=len(val.episodes),
                  train_samples=len(train),val_samples=len(val),original=str(original),
                  original_sha256=sha(original/'adapter_model.safetensors'),steps=limit,
                  selected_step=min(results[1:],key=lambda row:row['val_ce'])['step'],
                  adapted_sha256=sha(path/'best'/'adapter_model.safetensors'),
                  original_val_ce=before,adapted_val_ce=best,seed=SEED)
    done=path/'training_done.json'
    done.with_suffix('.tmp').write_text(json.dumps(metadata,indent=2))
    done.with_suffix('.tmp').replace(done)
    return path/'best'


def closed_loop(dataset,adapter):
    model,proc,stats,cfg,original=models(dataset,False,adapter)
    model=model.merge_and_unload().cuda().eval()
    model.norm_stats['real_arm']={'action':stats}
    policy=Policy.__new__(Policy)
    policy.proc=proc
    policy.model=model
    policy.stats=stats
    policy.info=dict(adapter=str(adapter),sha256=sha(adapter/'adapter_model.safetensors'),
                     parent_sha256=sha(original/'adapter_model.safetensors'),
                     revision=cfg['revision'],stats=stats,schema=json.loads((original/'schema.json').read_text()))
    rollout(dataset,OUT/'simple-sim-lora',OUT/'simple.json',88,'sim-lora',policy)
    rollout(dataset,OUT/'original-sim-lora','design.json',80,'sim-lora',policy)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',type=int,choices=(1,2,3))
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    dataset=args.dataset-1
    adapter=fit(dataset,args.smoke)
    gc.collect()
    torch.cuda.empty_cache()
    if not args.smoke:
        closed_loop(dataset,adapter)
    print('TRAINING_COMPLETE',dataset+1,flush=True)
