"""Image and instruction baseline with the same full-trajectory regression and training scenes."""
import numpy as np
from PIL import Image

from diagnosis_data import OUT, TRAIN, TEST, save_npz
from env import PiperTabletop, build, render_context
from planner import table_design
from readout import fit_and_predict


def features(image,prompt,prompts):
    # Fixed pooled RGB descriptors. The instruction is encoded by its class within this dataset.
    pixels=np.asarray(image.resize((24,24),Image.Resampling.BOX), dtype=np.float64).ravel()/255
    pixels/=max(np.linalg.norm(pixels),1e-10)
    text=np.array([p==prompt for p in prompts])
    return np.r_[pixels,.15*text]


def run(ds):
    model=build(ds)
    folder=OUT/'pixels'
    folder.mkdir(exist_ok=True)
    specs={i:table_design(ds,i) for i in (*TRAIN,*TEST)}
    prompts=sorted({spec['instruction'] for spec in specs.values()})
    x={}
    with render_context(model,144,256) as renderer:
        for i,spec in specs.items():
            scene=PiperTabletop(model,spec)
            x[i]=features(scene.observe(renderer),spec['instruction'],prompts)
    group=2 if ds==2 else 0
    teacher=np.array([np.load(f'teaching/s{group}_{i}.npy') for i in TRAIN])
    trajectory=fit_and_predict(np.array([x[i] for i in TRAIN]),teacher,np.array([x[i] for i in TEST]))
    for i,targets in zip(TEST,trajectory):
        spec=dict(specs[i],id=f'adapt{ds+1}_{i:04}')
        scene=PiperTabletop(model,spec)
        actions=[]
        for t in targets:
            action=np.r_[t[:6]-scene.d.qpos[:6],t[6]*1e6]
            scene.step(action)
            actions.append(action)
        import json
        score=scene.finish()
        save_npz(folder/(spec['id']+'.npz'),spec=json.dumps(spec),qpos=scene.trace,
                 actions=actions,trajectory=targets,score=json.dumps(score),sha256='pixels')
    print('PIXELS_COMPLETE',ds+1,flush=True)


if __name__=='__main__':
    for dataset in range(3):
        run(dataset)
