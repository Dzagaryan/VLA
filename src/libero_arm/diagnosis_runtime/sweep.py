"""Load one model per dataset and condition, then run both closed-loop trials and the readout adaptation."""
from rollout import *
import rollout,readout

if __name__=='__main__':
    a=sys.argv[1:]
    ds=int(a[0]);condition=a[1];experiment=a[2] if len(a)>2 and a[2]!='-' else None
    policy=Policy(ds,condition,experiment)
    rollout.main(ds,folder_for('trials',condition,experiment),'design.json',80,condition,policy,experiment)
    readout.run(ds,False,condition,policy,folder_for('adapted',condition,experiment),experiment)
    print('SWEEP_COMPLETE',ds,condition,experiment or NAMES[ds],flush=True)
