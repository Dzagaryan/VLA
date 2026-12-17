import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from observation import read_observation
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import AutoModelForVision2Seq, AutoProcessor, Trainer, TrainingArguments, set_seed
from training_report import TrainingReport
from result_paths import dataset_index_dir, image_root, results_for


MODEL = "openvla/openvla-7b"
REVISION = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"


class FullEpochTrainer(Trainer):
    """One loader batch per optimizer step, including the short last batch."""

    def prediction_step(self, model, inputs, *args, **kwargs):
        # Compute the original evaluation metrics, including on the entire original train index.
        inputs.pop("include_for_update")
        return super().prediction_step(model, inputs, *args, **kwargs)

    def training_step(self, model, inputs):
        # Trainer 4.40 floors len(loader) / gradient_accumulation_steps. Instead
        # accumulate inside an update so an epoch ends at its true last example.
        model.train()
        include = inputs.pop("include_for_update")
        size = len(inputs["labels"])
        valid = int(include.sum())
        assert valid > 0
        if valid < size:
            print("EXCLUDED",size-valid, "at update",self.state.global_step+1,flush=True)
            inputs["labels"][~include] = -100
        micro = self.args.per_device_eval_batch_size
        total = 0.0
        for start in range(0, size, micro):
            count = int(include[start:start + micro].sum())
            if not count:
                continue
            part = self._prepare_inputs({k: v[start:start + micro] for k, v in inputs.items()})
            with self.compute_loss_context_manager():
                # All examples have exactly seven supervised action tokens + EOS.
                loss = self.compute_loss(model, part) * (count / valid)
            self.accelerator.backward(loss)
            total = total + loss.detach()
        return total


class Demonstrations(Dataset):
    def __init__(self, root, split):
        self.root = image_root(root)
        with (dataset_index_dir(root) / f"{split}.jsonl").open(encoding="utf-8") as f:
            self.samples = [json.loads(line) for line in f]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        include = sample['session'] != 'paired/session_20261212_153735'
        return read_observation(self.root, sample), sample["instruction"], sample["action"], include


class ActionBatch:
    def __init__(self, processor, stats, vocab_size, n_bins):
        self.processor = processor
        self.low = np.asarray(stats["q01"])
        self.span = np.asarray(stats["q99"]) - self.low
        self.edges = np.linspace(-1, 1, n_bins)
        self.vocab_size = vocab_size

    def __call__(self, samples):
        tokenizer = self.processor.tokenizer
        inputs, labels, images = [], [], []
        keep = torch.tensor([s[-1] for s in samples],dtype=torch.bool)
        for image, task, action, include in samples:
            prompt = f"In: What action should the robot take to {task.strip().lower()}?\nOut:"
            prefix = tokenizer(prompt).input_ids
            # OpenVLA predict_action inserts this Llama whitespace before the first action.
            if prefix[-1] != 29871:
                prefix = prefix + [29871]
            scaled = np.divide(np.asarray(action) - self.low, self.span,
                               out=np.full_like(self.low, 0.5), where=self.span > 0) * 2 - 1
            tokens = self.vocab_size - np.digitize(np.clip(scaled, -1, 1), self.edges)
            answer = tokens.tolist() + [tokenizer.eos_token_id]
            inputs.append(torch.tensor(prefix + answer))
            labels.append(torch.tensor([-100] * len(prefix) + answer))
            images.append(image)
        ids = pad_sequence(inputs, batch_first=True, padding_value=tokenizer.pad_token_id)
        return dict(include_for_update=keep, input_ids=ids, attention_mask=ids.ne(tokenizer.pad_token_id),
                    pixel_values=self.processor.image_processor(images, return_tensors="pt")["pixel_values"],
                    labels=pad_sequence(labels, batch_first=True, padding_value=-100))


def main():
    parser = argparse.ArgumentParser(description="Single-GPU OpenVLA-7B LoRA fine-tuning")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=MODEL, help="HF model ID or local OpenVLA-7B snapshot")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--logging-steps", type=int, default=10, help="Optimizer steps between loss records")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", type=Path, help="Trainer checkpoint directory from the same run")
    parser.add_argument("--test-curve", action="store_true", help="Full train, validation and test CE at each epoch")
    args = parser.parse_args()
    if min(args.logging_steps, args.batch_size, args.accumulation, args.epochs) < 1:
        parser.error("Logging interval, batch size, accumulation and epochs must be positive")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("CUDA GPU with bf16 support required")
    if args.out.exists() and any(args.out.iterdir()) and not args.resume:
        parser.error("Use a new --out or specify --resume")
    set_seed(42)
    train = Demonstrations(args.data, "train")
    val = Demonstrations(args.data, "val")
    evaluation = val if len(val) else None
    if args.test_curve:
        if torch.cuda.device_count() != 1:
            parser.error("Select one GPU with CUDA_VISIBLE_DEVICES for the study")
        evaluation = {"train": train, "val": val, "test": Demonstrations(args.data, "test")}
        for extra in ("test_paired", "test_seen_corn"):
            if (dataset_index_dir(args.data) / f"{extra}.jsonl").is_file():
                evaluation[extra] = Demonstrations(args.data, extra)
        if not all(len(dataset) for dataset in evaluation.values()):
            parser.error("--test-curve requires nonempty train, validation and test splits")
    if not len(train):
        parser.error("Empty training split")
    source = dict(trust_remote_code=True)
    if args.model == MODEL:
        source["revision"] = REVISION
    processor = AutoProcessor.from_pretrained(args.model, **source)
    base = AutoModelForVision2Seq.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                  low_cpu_mem_usage=True, **source)
    metadata = dataset_index_dir(args.data)
    stats = json.loads((metadata / "dataset_statistics.json").read_text())
    collate = ActionBatch(processor, stats["real_arm"]["action"], base.vocab_size, base.config.n_action_bins)
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0,
                                            target_modules="all-linear", bias="none"))
    model.print_trainable_parameters()
    options = TrainingArguments(
        output_dir=str(args.out), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size * (args.accumulation if args.test_curve else 1),
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=1 if args.test_curve else args.accumulation, learning_rate=args.lr, bf16=True,
        evaluation_strategy="epoch" if len(val) else "no", save_strategy="epoch",
        save_total_limit=None, logging_steps=args.logging_steps, logging_first_step=True, report_to=[],
        dataloader_num_workers=args.workers, remove_unused_columns=False, prediction_loss_only=True, disable_tqdm=True, logging_nan_inf_filter=False,
        label_names=["labels"], seed=42,
    )
    run_info = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    run_info.update(train_samples=len(train), val_samples=len(val), gpu=torch.cuda.get_device_name(),
                    revision=getattr(base.config, "_commit_hash", None), seed=options.seed,
                    bf16=options.bf16, lora_rank=model.peft_config["default"].r,
                    lora_alpha=model.peft_config["default"].lora_alpha)
    run_info["excluded_training_session"] = "paired/session_20261212_153735"
    run_info["effective_train_samples"] = sum(r["session"]!=run_info["excluded_training_session"] for r in train.samples)
    assert run_info["effective_train_samples"]==3989
    if args.test_curve:
        run_info["split_samples"] = {key: len(dataset) for key, dataset in evaluation.items()}
    trainer_class = FullEpochTrainer if args.test_curve else Trainer
    trainer = trainer_class(model=model, args=options, data_collator=collate, train_dataset=train,
                            eval_dataset=evaluation, callbacks=[TrainingReport(results_for(args.out), run_info, metadata)])
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    adapter = args.out / "adapter"
    trainer.save_model(str(adapter))
    for filename in ["dataset_statistics.json", "schema.json"]:
        shutil.copyfile(metadata / filename, adapter / filename)


if __name__ == "__main__":
    main()
