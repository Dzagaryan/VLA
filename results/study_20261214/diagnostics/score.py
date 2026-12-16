"""Audit teacher-forced token probabilities, and separately predict actions with no ground-truth prefix."""
import csv, json, sys
from pathlib import Path
from datetime import datetime
import numpy as np
from study import PROJECT, RESULTS, split_dir, read_json
from verify_series import weights_sha, csv_rows
from evaluate import read_index, load_predictor
from observation import read_observation
from result_paths import image_root
from torch.utils.data import DataLoader
import torch
from peft import PeftModel
from train import ActionBatch, Demonstrations, AutoProcessor,AutoModelForVision2Seq,MODEL,REVISION

data=split_dir('paired-both')
temps=[0.7,0.85,1.,1.15,1.3,1.45,1.6,1.8,2.,2.3,2.6,3.]
def now(*args): print(datetime.now(),*args,flush=True)
def load_teacher(folder):
    opts=dict(trust_remote_code=True,revision=REVISION)
    p=AutoProcessor.from_pretrained(MODEL,**opts)
    base=AutoModelForVision2Seq.from_pretrained(MODEL,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,**opts)
    stats=read_json(folder/'dataset_statistics.json')['real_arm']['action']
    collate=ActionBatch(p,stats,base.vocab_size,base.config.n_action_bins)
    model=PeftModel.from_pretrained(base,folder).to('cuda').eval()
    return model,collate

@torch.inference_mode()
def teacher(name,epoch,folder):
    model,collate=load_teacher(folder)
    for part in ('val','test','train'):
        dataset=Demonstrations(data,part)
        items=DataLoader(dataset,batch_size=8,num_workers=3,shuffle=False,collate_fn=collate)
        collected=[]
        for i,batch in enumerate(items):
            x={k:v.cuda() for k,v in batch.items()}
            labels=x['labels'][:,-8:]
            assert (labels>=0).all() and (x['labels'][:,:-8]==-100).all()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                result=model(**x)
            z=result.logits[:,-9:-1,:].float()
            loss=result.loss.item()
            del result
            logprob=z.log_softmax(-1)
            logmax,pred=logprob.max(-1)
            ce=-logprob.gather(-1,labels.unsqueeze(-1)).squeeze(-1)
            assert abs(loss-ce.mean().item())<1.e-4
            scores=[labels.float(),pred.float(),logmax.exp(),ce]
            for t in temps:
                scores.append(ce if t==1. else -(z/t).log_softmax(-1).gather(-1,labels.unsqueeze(-1)).squeeze(-1))
            collected.append(torch.stack(scores,dim=-1).cpu().numpy())
            if i%150==149:now(name,epoch,part,i+1,len(items))
        vals=np.concatenate(collected)
        field={'val':'eval_loss','train':'eval_train_loss','test':'eval_test_loss'}[part]
        record=next(float(r[field]) for r in csv_rows(RESULTS/name/'metrics.csv') if r[field] and int(float(r['epoch']))==epoch)
        delta=abs(vals[:,:,3].mean()-record)
        now('CE',name,epoch,part,len(vals),vals[:,:,3].mean(),record,'diff',delta)
        dest=Path('scores')/f'{name}-{epoch}-{part}.npz'
        with dest.open('xb') as f:
            np.savez_compressed(f,values=vals,temps=temps,sessions=[r['session'] for r in dataset.samples],times=[r['t_ns'] for r in dataset.samples],logged=record)
        assert delta<0.015,delta
def generate(name,epoch,folder):
    fn=load_predictor(PROJECT/'runs'/name,folder)
    with (Path('scores')/f'{name}-{epoch}.jsonl').open('x') as out:
        for part in ['test','val']:
            for i,r in enumerate(read_index(data/f'{part}.jsonl'),1):
                im=read_observation(image_root(data),r)
                a=np.asarray(fn(im,r['instruction']),dtype=float)
                assert a.shape==(7,) and np.all(np.isfinite(a))
                print(json.dumps(dict(split=part,session=r['session'],t_ns=r['t_ns'],image=r['image'],target=r['action'],pred=a.tolist())),file=out)
                if i%200==0:now('predict',name,epoch,part,i);out.flush()
if __name__=='__main__':
    mode,name,e=sys.argv[1:]
    epoch=int(e)
    folder=PROJECT/'runs'/name/f'checkpoint-{263*epoch}'
    sha=weights_sha(folder,data)
    if name=='study-paired-both':
        assert sha==next(r['sha256'] for r in csv_rows(RESULTS/'study/epochs.csv') if r['experiment']=='paired-both' and int(r['epoch'])==epoch)
    now(mode,name,epoch,sha)
    (teacher if mode=='teacher' else generate)(name,epoch,folder)
    now('DONE',mode,name,epoch)
