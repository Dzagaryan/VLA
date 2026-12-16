from collections import Counter,defaultdict
import numpy as np
from pathlib import Path
import csv
from study import split_dir,read_json,EXPERIMENTS,PROJECT
from evaluate import read_index
from safetensors import safe_open
def write(name,rows):
    with Path(name).open('x', encoding='utf-8', newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def analyze():
    summary=[]; sessions=[]
    for name in EXPERIMENTS:
        root=split_dir(name)
        stats=read_json(root/'dataset_statistics.json')['real_arm']['action']
        lo=np.array(stats['q01']); hi=np.array(stats['q99'])
        for part in ('train','val','test'):
            samples=list(read_index(root/(part+'.jsonl')))
            groups=defaultdict(list)
            for s in samples:groups[s['session']].append(s)
            counts=np.array(sorted((len(rr) for rr in groups.values()),reverse=True))
            action=np.array([s['action'] for s in samples])
            quantized=np.digitize(np.clip((action-lo)/(hi-lo),0.,1.),np.linspace(0,1,256))
            clipped=(action<lo)|(action>hi)
            intervals=[]; overlap=0
            for sid,rs in groups.items():
                t=np.array([r['t_ns'] for r in rs])
                delta=np.diff(t)/1e6
                assert (delta>0).all()
                intervals.extend(delta)
                overlap+=int((delta<100).sum())
                sessions.append(dict(experiment=name,split=part,session=sid,frames=len(rs),span_ms=(t[-1]-t[0])/1e6,
                                     n_overlapping=int((delta<100).sum()),
                                     joint_motion_mrad=np.mean(np.abs([x['action'][:6] for x in rs]))*1000,
                                     grip_mean=np.mean([x['action'][6] for x in rs])))
            rec=dict(experiment=name,split=part,sessions=len(groups),frames=len(samples),
                  top1_frames=counts[0],top5_share_pct=100*counts[:5].sum()/counts.sum(),
                  top10_share_pct=100*counts[:10].sum()/counts.sum(),median_frames=np.median(counts),
                  min_frames=counts.min(),weighted_session_count=counts.sum()**2/np.sum(counts**2),
                  overlapping_pct=100*overlap/len(intervals),p50_gap_ms=np.median(intervals),
                  instructions=len(set(r['instruction'] for r in samples)),
                  unique_7token_actions=len(np.unique(quantized,axis=0)),
                  joint_clip_pct=100*clipped[:,:6].mean(),grip_clip_pct=100*clipped[:,6].mean(),
                  grip_top2_bins_pct=100*sum(c for k,c in Counter(quantized[:,6]).most_common(2))/len(samples),
                  joint_motion_mrad=np.abs(action[:,:6]).mean()*1000)
            summary.append(rec)
            if name=='paired-both' or part=='train': print(rec)
    write('datasets.csv',summary)
    write('sessions.csv',sessions)
    p=PROJECT/'runs/study-paired-both/checkpoint-263/adapter_model.safetensors'
    parts=Counter()
    with safe_open(p,framework='numpy') as file:
        for key in file.keys():
            if 'lora_' in key:
                module='vision' if 'vision_backbone' in key else ('projector' if 'projector' in key else 'language')
                parts[module]+=int(np.prod(file.get_slice(key).get_shape()))
    print(parts,sum(parts.values()))
if __name__=='__main__':analyze()
