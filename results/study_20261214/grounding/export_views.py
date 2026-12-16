from pathlib import Path
import json,shutil
root=Path('prompts/grounding')
dest=root/'views'
dest.mkdir(exist_ok=True)
for i,s in enumerate(json.loads((root/'index.json').read_text())[:18]):
    for r in s['rows']:
        dt=(r['t_ns']-s['rows'][0]['t_ns'])/1e9
        if dt>=1:break
        if dt>0 and (i not in (0,2,3,5,8) or abs(dt-{0:.400403,2:.533504,3:.50012,5:.633378,8:.533599}[i])>.0001):continue
        for key in ['image','image_secondary']:
            suffix='early' if dt>0 else 'first'
            if dt>0:shutil.copyfile(Path("data")/r['image_dataset']/r[key],dest/f"{i}_{suffix}_{key}.jpg")
            else:shutil.copyfile(Path("data")/r['image_dataset']/r[key],dest/f"{i}_{key}.jpg")
