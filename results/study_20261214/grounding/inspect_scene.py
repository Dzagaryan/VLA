from pathlib import Path
import json,csv
from collections import defaultdict
import cv2,numpy as np
from study import split_dir,RAW,SOURCES,PROJECT
from evaluate import read_index
out=Path('prompts/grounding')
out.mkdir(exist_ok=True)
root=split_dir('all-objects')
index=[]
for part in ['test','val','train']:
    groups=defaultdict(list)
    for r in read_index(root/(part+'.jsonl')):
        groups[r['session']].append(r)
    for s,rows in sorted(groups.items()):
        r=rows[0]
        folder=RAW/SOURCES[r['object']]/s.split('/')[-1]
        if not index:
            print(folder, list(folder.glob('*.csv')))
            print((folder/'motion.csv').read_text()[:800])
        index.append(dict(part=part,session=s,folder=str(folder),rows=rows))
(out/'index.json').write_text(json.dumps(index))
for start in range(0,len(index),18):
    mosaic=np.zeros((6*200,3*340,3),np.uint8)
    for i,rec in enumerate(index[start:start+18]):
        r=rec['rows'][0]
        path=PROJECT/'data'/r['image_dataset']/r['image_secondary']
        im=cv2.imread(str(path))
        if not i: print(im.shape)
        tile=mosaic[i//3*200:i//3*200+200,i%3*340:(i%3+1)*340]
        tile[:175,:338]=cv2.resize(im,(338,175),interpolation=cv2.INTER_AREA)
        cv2.putText(tile,f"{start+i} {rec['part']} {r['session'][:4]} {r['session'][-6:]}  {len(rec['rows'])}f",(4,192),0,.52,(255,255,255),1,cv2.LINE_AA)
    cv2.imwrite(str(out/f'grid{start}.jpg'),mosaic)
