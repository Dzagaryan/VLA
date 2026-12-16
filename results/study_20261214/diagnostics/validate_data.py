from observations import *
root=Path(read_json(split_dir('paired-both')/'schema.json')['sources']['paired'])
records=[]
for part in ['train','val','test']:
    groups=defaultdict(list)
    for r in read_index(split_dir('paired-both')/(part+'.jsonl')):
        groups[r['session']].append(r)
    for sid,rs in groups.items():
        with (root/sid.split('/')[-1]/'motion.csv').open() as f:
            v=[int(r['grip_pos']) for r in csv.DictReader(f) if int(r['gripper_ts_ns'])>0]
        records.append(dict(split=part,session=sid,observations=len(rs),raw_rows=len(v),
                  grip_min=min(v),grip_max=max(v),grip_span=max(v)-min(v),stationary=sum(not any(x['action'][:6]) for x in rs)))
ordered=sorted(records,key=lambda r:r['grip_span'])
assert len(ordered)==99
print(ordered[:3])
write('raw_grip.csv',ordered)
