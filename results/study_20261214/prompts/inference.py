"""Run from the study workspace after sourcing activate.sh. Only the noun varies."""
import gc
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForVision2Seq, AutoProcessor
from evaluate import read_index
from observation import read_observation
from result_paths import image_root
from study import PROJECT, RESULTS, OBJECTS, split_dir, read_json
from verify_series import csv_rows, weights_sha

OUT = Path(__file__).resolve().parent
NOUNS = (*OBJECTS, 'object')
TASK = "pick up the {} from the table and place it on the plate marked with a cross"


def sample(name, data):
    excluded = name.removeprefix('holdout-')
    expected = set(OBJECTS) - {excluded}
    seen = set()
    for part in ('train','val'):
        rows = list(read_index(data / (part+'.jsonl')))
        assert {r['object'] for r in rows} == expected
        assert all(r['instruction']==TASK.format(r['object']) for r in rows)
        seen.update(r['session'] for r in rows)
        print(name, part, sorted(expected), len(rows))
    file = 'test.jsonl' if name=='all-objects' else 'unseen_all.jsonl'
    groups = defaultdict(list)
    for r in read_index(data / file):
        assert r['session'] not in seen and r['instruction']==TASK.format(r['object'])
        assert name=='all-objects' or r['object']==excluded
        groups[r['session']].append(r)
    # One midpoint per equal-count stratum. Never duplicate a frame in short sessions.
    out = []
    for sid, rows in sorted(groups.items()):
        n = min(len(rows), 8)
        out.extend(rows[int((i+.5)*len(rows)/n)] for i in range(n))
    print(name, len(groups), 'sessions', len(out), 'frames')
    return out


@torch.inference_mode()
def decode(model, ids, pixels, stats):
    # The first multimodal pass supports batches. Subsequent steps use the same
    # cached language model as OpenVLA's single-example generation wrapper.
    result = model(input_ids=ids, attention_mask=torch.ones_like(ids),pixel_values=pixels,
                   use_cache=True,return_dict=True)
    tokens = []
    for i in range(7):
        token = result.logits[:,-1].argmax(dim=1,keepdim=True)
        tokens.append(token)
        if i<6:
            result = model.language_model(input_ids=token,past_key_values=result.past_key_values,
                                          use_cache=True,return_dict=True)
    idx = model.vocab_size - torch.cat(tokens,1).cpu().numpy() - 1
    assert (idx>=0).all() and (idx<model.config.n_action_bins).all()
    low, high = map(np.array,(stats['q01'],stats['q99']))
    return low + .5*(model.bin_centers[idx.clip(0,len(model.bin_centers)-1)] + 1)*(high-low)


def evaluate(name):
    target = OUT / (name+'.jsonl')
    if target.exists():
        return
    data = split_dir(name)
    rows = sample(name, data)
    meta, = [r for r in csv_rows(RESULTS/'study/epochs.csv') if r['experiment']==name and r['selected']=='True']
    run = PROJECT/'runs'/('study-'+name)
    folder = run / ('checkpoint-'+meta['checkpoint'])
    assert weights_sha(folder,data)==meta['sha256']
    cfg = read_json(RESULTS/run.name/'run_config.json')
    opts = dict(trust_remote_code=True,revision=cfg['revision'])
    processor = AutoProcessor.from_pretrained(cfg['model'],**opts)
    base = AutoModelForVision2Seq.from_pretrained(cfg['model'],torch_dtype=torch.bfloat16,
                                                 low_cpu_mem_usage=True,**opts)
    model = PeftModel.from_pretrained(base,folder).merge_and_unload().to('cuda').eval()
    model.norm_stats.update(read_json(folder/'dataset_statistics.json'))
    stats = model.get_action_stats('real_arm')
    prompts = ['In: What action should the robot take to '+TASK.format(n)+'?\nOut:' for n in NOUNS]
    seqs = [processor.tokenizer(s).input_ids for s in prompts]
    seqs = [s if s[-1]==29871 else s+[29871] for s in seqs]
    print('token lengths',list(map(len,seqs)))
    assert len(set(map(tuple,seqs)))==4
    tmp = target.with_suffix('.tmp')
    with tmp.open('w') as stream:
        for start in range(0,len(rows),8):
            batch = rows[start:start+8]
            images = [read_observation(image_root(data),r) for r in batch]
            px = processor.image_processor(images,return_tensors='pt')['pixel_values'].to('cuda',torch.bfloat16)
            # Duplicate the first noun to measure any within-batch numerical variation.
            pred = {}
            for length in sorted(set(map(len,seqs))):
                keys = [j for j,s in enumerate(seqs) if len(s)==length]
                if 0 in keys:
                    keys.append(4)
                ids = torch.tensor([seqs[k%4] for k in keys],device='cuda').repeat(len(batch),1)
                vals = decode(model,ids,px.repeat_interleave(len(keys),dim=0),stats).reshape(len(batch),len(keys),7)
                for j,k in enumerate(keys):
                    pred[k] = vals[:,j]
            assert np.array_equal(pred[0],pred[4])
            for i,r in enumerate(batch):
                entry = {k:r[k] for k in ('session','image','t_ns','object','action')}
                entry.update(checkpoint=meta['checkpoint'],pred={noun:pred[j][i].tolist() for j,noun in enumerate(NOUNS)})
                if start==0 or (start%64==0 and i==0):
                    with torch.inference_mode():
                        inputs = processor(prompts[NOUNS.index(r['object'])],images[i],return_tensors='pt')
                        ref = model.predict_action(input_ids=inputs.input_ids.cuda(),pixel_values=inputs.pixel_values.to('cuda',torch.bfloat16),
                                                   unnorm_key='real_arm',do_sample=False)
                    entry['single']=ref.tolist()
                print(json.dumps(entry),file=stream)
            if start%64==0:
                print(name,start+len(batch),len(rows))
    tmp.rename(target)
    print('DONE',name)


if __name__=='__main__':
    for exp in [*('holdout-'+x for x in OBJECTS),'all-objects']:
        evaluate(exp)
        gc.collect()
        torch.cuda.empty_cache()
    print('COMPLETE')
