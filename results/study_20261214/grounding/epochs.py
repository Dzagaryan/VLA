from assess import *

table=[]
details=[]
source={}
for e in [1,2,3]:
    suffix='' if e==1 else '@'+str(e)
    path=Path(f'all-objects{suffix}.jsonl')
    if not path.exists():continue
    raw=[json.loads(line) for line in path.read_text().splitlines()]
    assert all(r['model']=='all-objects' and int(r['step'])==282*e for r in raw)
    rows=[parse(r) for r in raw if r['i']<18]
    assert len(rows)==48
    keys=[(r['i'],r['time'],r['sha']) for r in rows]
    if e==1:source=keys
    assert keys==source
    first=[r for r in rows if r['time']==0]
    test=[r for r in rows if r['i']<9]
    directed=[]
    for i in range(9):
        strong=[r for r in test if r['i']==i and np.linalg.norm(r['vec'][4])>=5 and angular(r)[0][4]==r['label']]
        if strong:directed.append(min(strong,key=lambda r:r['time']))
    assert [r['i'] for r in directed]==[0,2,3,5,6,8]
    for name,group in [('test',first[:9]),('validation',first[9:]),('test_directed',directed),('test+val',first)]:
        row=stats(group,name)
        row.update(epoch=e,checkpoint=282*e,
                   different_targets=sum(len(set(angular(r)[0][:3])-{-1})>1 for r in group),
                   three_same_moving=sum(len(set(angular(r)[0][:3]))==1 and int(angular(r)[0][0])>=0 for r in group),
                   j1_constant=sum(np.ptp(r['j1'][:3])==0 for r in group),
                   test_j1_below_1mrad=int(np.sum(abs(np.array([r['j1'][:3] for r in test]))<.001)))
        table.append(row)
        for r in group:
            ids=angular(r)[0]
            print(e,name,r['i'],ids) if name=='test_directed' else None
            for j,k in enumerate(objects+['object','human']):
                details.append(dict(epoch=e,group=name,id=r['i'],session=idx[r['i']]['session'],time=r['time'],
                       prompt=k,closest=objects[ids[j]] if ids[j]>=0 else 'still',
                       dx_mm=r['vec'][j,0],dy_mm=r['vec'][j,1],j1_mrad=r['j1'][j]*1000))
write('epochs.csv',table)
write('epoch-directions.csv',details)
