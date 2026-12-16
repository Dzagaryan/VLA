"""Cache action-prefix representations from the original frozen OpenVLA checkpoint."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, AutoModelForVision2Seq
from train import MODEL, REVISION
from observation import read_observation
from study import PROJECT, OBJECTS

ROOT = Path(__file__).resolve().parent
SCENES = json.loads((PROJECT/'prompts/grounding/index.json').read_text())
NOUNS = [*OBJECTS,'object']
ROWS = [r for s in SCENES for r in s['rows']]


class Images(Dataset):
    def __init__(self,processor):
        self.pre = processor.image_processor

    def __len__(self):
        return len(ROWS)

    def __getitem__(self,i):
        image = read_observation(PROJECT/'data/unused',ROWS[i])
        return self.pre([image],return_tensors='pt')['pixel_values'][0]


def prompt(k):
    return f'pick up the {k} from the table and place it on the plate marked with a cross'


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    assert all(r['instruction']==prompt(r['object']) for r in ROWS)
    target=ROOT/'features'
    target.mkdir(exist_ok=True)
    metadata=dict(revision=REVISION,nouns=NOUNS,frames=[[r['session'],r['t_ns']] for r in ROWS])
    meta=target/'manifest.json'
    if meta.exists():
        assert json.loads(meta.read_text())==metadata
    else:
        meta.write_text(json.dumps(metadata))
    opts=dict(revision=REVISION,trust_remote_code=True)
    processor=AutoProcessor.from_pretrained(MODEL,**opts)
    model=AutoModelForVision2Seq.from_pretrained(MODEL,torch_dtype=torch.bfloat16,
                   low_cpu_mem_usage=True,**opts).to('cuda').eval()
    ids=[processor.tokenizer(f'In: What action should the robot take to {prompt(k)}?\nOut:').input_ids for k in NOUNS]
    ids=[s if s[-1]==29871 else s+[29871] for s in ids]
    # Right padding does not affect causal hidden states at earlier positions.
    ends=torch.tensor([len(s)-1 for s in ids],device='cuda')
    tokens=torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in ids],batch_first=True,
              padding_value=processor.tokenizer.pad_token_id).cuda()
    lang=model.get_input_embeddings()(tokens)
    print('Checkpoint',REVISION, 'nouns', NOUNS,'lengths',ends+1)
    loader=DataLoader(Images(processor),batch_size=8,num_workers=4,shuffle=False,pin_memory=True)
    start=time.monotonic()
    hidden={}
    def hook(layer,inputs,output):
        hidden['mid']=output[0][torch.arange(len(output[0]),device='cuda'),pos].clone()
    handle=model.language_model.model.layers[15].register_forward_hook(hook)
    for it,batch in enumerate(loader):
        path=target/f'{it:04}.npz'
        if path.is_file():
            continue
        pixels=batch.to('cuda',torch.bfloat16)
        n=len(batch)
        patches=model.vision_backbone(pixels)
        visual=patches.reshape(n,4,4,4,4,-1).float().mean((2,4)).flatten(1)
        projected=model.projector(patches).repeat_interleave(len(NOUNS),dim=0)
        text=lang.repeat(n,1,1)
        pos=ends.repeat(n)+projected.shape[1]
        fused=torch.cat([text[:,:1],projected,text[:,1:]],dim=1)
        out=model.language_model.model(inputs_embeds=fused,use_cache=False,return_dict=True)
        last=out.last_hidden_state[torch.arange(n*4,device='cuda'),pos]
        if it==0:
            handle.remove()
            for k in range(4):
                ref=model(input_ids=torch.tensor([ids[k]],device='cuda'),pixel_values=pixels[:1],use_cache=False,return_dict=True,
                          output_hidden_states=True)
                sim=torch.nn.functional.cosine_similarity(ref.hidden_states[-1][0,-1].float(),last[k].float(),dim=0)
                print('prefix agreement',NOUNS[k],sim.item())
                assert sim>.99
            handle=model.language_model.model.layers[15].register_forward_hook(hook)
        features=torch.cat([hidden['mid'],last],dim=1).reshape(n,4,-1)
        assert torch.isfinite(features).all() and torch.isfinite(visual).all()
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez(f,vision=visual.half().cpu().numpy(),vla=features.half().cpu().numpy())
        tmp.replace(path)
        if it%20==0:print('features',it+1,len(loader),round(time.monotonic()-start,1))
    handle.remove()
    print('FEATURES_COMPLETE',len(ROWS))


if __name__=='__main__':
    main()
