"""Model variants evaluated in the simulator: the unmodified OpenVLA-7B or a LoRA epoch checkpoint."""
from env import *
import csv,hashlib

RUNS=PROJECT/'runs'

def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def folder_for(family_name,condition,experiment=None):
    """Result folder for a model variant. The reference condition keeps the original folder name."""
    tag=condition if not experiment else experiment+'-'+condition
    return family_name if tag=='selected' else f'{family_name}-{tag}'

def run_directory(experiment):
    """Series runs are named study-<experiment>. Longer runs such as overfit-<experiment> keep their own name."""
    for name in (RUNS/('study-'+experiment),RUNS/experiment):
        if (name/'adapter'/'dataset_statistics.json').is_file():return name
    raise KeyError(experiment)

def loss_rows(run):
    return list(csv.DictReader(open(PROJECT/'results'/run.name/'metrics.csv')))

def epoch_steps(run):
    """Optimizer step closing each epoch. Trainer records validation cross-entropy once per epoch."""
    steps=sorted({int(r['step']) for r in loss_rows(run) if r['eval_loss']})
    assert steps and steps==list(range(steps[-1]//len(steps),steps[-1]+1,steps[-1]//len(steps))),steps
    return steps

def selected_step(run):
    rows=[(float(r['eval_loss']),int(r['step'])) for r in loss_rows(run) if r['eval_loss']]
    return min(rows)[1]

def resolve(condition,experiment):
    """Return adapter path (None for the base model), its checksum and the run directory."""
    run=run_directory(experiment)
    if condition=='base':return None,'base',run
    if condition.startswith('ep') and condition[2:].isdigit():
        step=epoch_steps(run)[int(condition[2:])-1]
    elif condition=='selected':step=selected_step(run)
    elif condition.startswith('step') and condition[4:].isdigit():
        step=int(condition[4:]);assert step in epoch_steps(run),step
    else:raise ValueError(condition)
    path=run/('checkpoint-%d'%step)
    assert (path/'adapter_model.safetensors').is_file(),path
    checksum=file_sha(path/'adapter_model.safetensors')
    recorded=[r for r in csv.DictReader(open(PROJECT/'results/study/epochs.csv'))
              if r['experiment']==experiment and r['checkpoint']==str(step)]
    assert not recorded or recorded[0]['sha256']==checksum
    return path,checksum,run
