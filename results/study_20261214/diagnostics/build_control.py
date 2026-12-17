from pathlib import Path
src=Path('../src/train.py').read_text(encoding='utf-8-sig')
def edit(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
edit('    def training_step(self, model, inputs):','''    def prediction_step(self, model, inputs, *args, **kwargs):
        # Compute the original evaluation metrics, including on the entire original train index.
        inputs.pop("include_for_update")
        return super().prediction_step(model, inputs, *args, **kwargs)

    def training_step(self, model, inputs):''')
edit('        size = len(inputs["labels"])','''        include = inputs.pop("include_for_update")
        size = len(inputs["labels"])
        valid = int(include.sum())
        assert valid > 0
        if valid < size:
            print("EXCLUDED",size-valid, "at update",self.state.global_step+1,flush=True)
            inputs["labels"][~include] = -100''')
edit('            part = self._prepare_inputs','''            count = int(include[start:start + micro].sum())
            if not count:
                continue
            part = self._prepare_inputs''')
edit('(len(part["labels"]) / size)','(count / valid)')
edit('        return read_observation(self.root, sample), sample["instruction"], sample["action"]','''        include = sample['session'] != 'paired/session_20261212_153735'
        return read_observation(self.root, sample), sample["instruction"], sample["action"], include''')
edit('        for image, task, action in samples:', '''        keep = torch.tensor([s[-1] for s in samples],dtype=torch.bool)
        for image, task, action, include in samples:''')
edit('        return dict(input_ids=ids,','        return dict(include_for_update=keep, input_ids=ids,')
edit('    if args.test_curve:\n        run_info["split_samples"]','''    run_info["excluded_training_session"] = "paired/session_20261212_153735"
    run_info["effective_train_samples"] = sum(r["session"]!=run_info["excluded_training_session"] for r in train.samples)
    assert run_info["effective_train_samples"]==3989
    if args.test_curve:
        run_info["split_samples"]''')
with open('train_masked.py','x') as out:out.write(src)
