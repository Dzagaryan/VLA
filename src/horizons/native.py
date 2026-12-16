"""One matched LoRA epoch on the same real two-camera recordings, 500 ms horizon."""
import csv
import hashlib
import json
from pathlib import Path
import math
import shutil
import numpy as np
from cohort import HERE, NOUNS
from study import PROJECT, RESULTS, split_dir
from result_paths import image_root
from evaluate import read_index, load_predictor
from observation import read_observation

DATA=RESULTS/'horizon-500-data'
RUN=PROJECT/'runs/horizon-500-all'
REPORT=RESULTS/RUN.name


def train_epoch():
    import torch
    from peft import get_peft_model, LoraConfig
    from transformers import TrainingArguments, TrainerCallback, set_seed, AutoModelForVision2Seq, AutoProcessor
    from train import MODEL,REVISION,ActionBatch,Demonstrations,FullEpochTrainer
    from training_report import TrainingReport
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    assert not RUN.exists(), f'Never overwrite a previous run: {RUN}'
    previous=json.loads((RESULTS/'study-all-objects/run_config.json').read_text())
    assert previous['revision']==REVISION and previous['lr']==2e-4 and previous['seed']==42
    set_seed(42)
    train=Demonstrations(DATA,'train')
    val=Demonstrations(DATA,'val')
    test=Demonstrations(DATA,'test')
    original=Demonstrations(split_dir('all-objects'),'train')
    assert len(train)==len(original)==4505
    for a,b in zip(train.samples, original.samples):
        assert dict(a,action=b['action'])==b
    opts=dict(revision=REVISION,trust_remote_code=True)
    proc=AutoProcessor.from_pretrained(MODEL,**opts)
    base=AutoModelForVision2Seq.from_pretrained(MODEL,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,**opts)
    stats=json.loads((DATA/'dataset_statistics.json').read_text())
    collator=ActionBatch(proc,stats['real_arm']['action'],base.vocab_size,base.config.n_action_bins)
    model=get_peft_model(base,LoraConfig(r=16,lora_alpha=16,lora_dropout=0.,target_modules='all-linear',bias='none'))
    model.print_trainable_parameters()
    class StopAfterFirst(TrainerCallback):
        def on_epoch_end(self,args,state,control,**kwargs):
            control.should_training_stop=True
            return control
    # Keep the original scheduler (846 planned steps), stop after the identical 282 updates.
    opts=TrainingArguments(output_dir=str(RUN),num_train_epochs=3,per_device_train_batch_size=16,
         per_device_eval_batch_size=8,gradient_accumulation_steps=1,learning_rate=2e-4,bf16=True,
         evaluation_strategy='epoch',save_strategy='epoch',logging_steps=1,logging_first_step=True,
         report_to=[],disable_tqdm=True,logging_nan_inf_filter=False,dataloader_num_workers=4,
         remove_unused_columns=False,prediction_loss_only=True,label_names=['labels'],seed=42)
    info=dict(model=MODEL,revision=REVISION,data=str(DATA),out=str(RUN),seed=42,lr=2e-4,
              batch_size=8,accumulation=2,lora_rank=16,lora_alpha=16,planned_epochs=3,stop_after=1,
              train_samples=len(train),val_samples=len(val),test_samples=len(test),horizon_ms=500)
    trainer=FullEpochTrainer(model=model,args=opts,data_collator=collator,train_dataset=train,
         eval_dataset=val,callbacks=[TrainingReport(REPORT,info,DATA),StopAfterFirst()])
    trainer.train()
    assert trainer.state.global_step==282 and trainer.state.max_steps==846
    assert abs(trainer.state.epoch-1)<1e-6
    with (REPORT/'metrics.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['loss']]
    with (RESULTS/'study-all-objects/metrics.csv').open() as f:
        baseline=[r for r in csv.DictReader(f) if r['loss']][:282]
    assert len(rows)==len(baseline)==282
    assert all(r['step']==b['step'] and math.isfinite(float(r['loss'])) and
               abs(float(r['learning_rate'])-float(b['learning_rate']))<1e-12 for r,b in zip(rows,baseline))
    print('MATCHED_EPOCH_OK',trainer.state.global_step,flush=True)


def evaluate():
    ckpt=RUN/'checkpoint-282'
    assert json.loads((ckpt/'schema.json').read_text())['horizon_ms']==500
    assert (ckpt/'dataset_statistics.json').read_bytes()==(DATA/'dataset_statistics.json').read_bytes()
    rows=list(read_index(DATA/'test.jsonl'))
    orig=list(read_index(split_dir('all-objects')/'test.jsonl'))
    assert len(rows)==len(orig)==463
    assert all(dict(a,action=b['action'])==b for a,b in zip(rows,orig))
    # Exact same 23 observations as the 100 ms position experiment.
    early={(r['session'],r['t_ns']):r for r in read_index(PROJECT/'prompts/grounding/all-objects.jsonl')
           if r['part']=='test'}
    assert len(early)==23
    cache=HERE/'native.jsonl'
    saved=list(read_index(cache)) if cache.exists() else []
    sha=hashlib.sha256((ckpt/'adapter_model.safetensors').read_bytes()).hexdigest()
    for prev,r in zip(saved,rows):
        assert prev['sha256']==sha and prev['session']==r['session'] and prev['t_ns']==r['t_ns']
    if len(saved)<len(rows):
        fn=load_predictor(RUN,ckpt)
        with cache.open('a') as stream:
            for j,r in enumerate(rows[len(saved):],len(saved)):
                key=(r['session'],r['t_ns'])
                image=read_observation(image_root(DATA),r)
                px=hashlib.sha256(image.tobytes()).hexdigest()
                if key in early:
                    assert px==early[key]['pixels_sha256']
                pred={}
                for obj in NOUNS if key in early else [r['object']]:
                    task=r['instruction'].replace('the '+r['object']+' from','the '+obj+' from')
                    assert 'the '+obj+' from' in task
                    prediction=fn(image,task)
                    assert prediction.shape==(7,) and np.isfinite(prediction).all()
                    pred[obj]=prediction.tolist()
                print(json.dumps(dict(session=r['session'],t_ns=r['t_ns'],image=r['image'],object=r['object'],
                    target=r['action'],pred=pred,pixels_sha256=px,sha256=sha)),file=stream,flush=True)
                if j%25==0:print('evaluation',j+1,len(rows),flush=True)
    report=list(read_index(cache))
    assert len(report)==463 and sum(len(r['pred']) for r in report)==532
    for key in ['run_config.json','metrics.csv']:
        shutil.copyfile(REPORT/key,HERE/key)
    print('NATIVE_COMPLETE',sha)


if __name__=='__main__':
    import sys
    if sys.argv[1]=='train':train_epoch()
    elif sys.argv[1]=='evaluate':evaluate()
    else: raise ValueError(sys.argv[1])
