"""Offline tests. No OpenVLA downloads, server access or real robot commands."""
import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

import result_paths
import study
from evaluate import evaluate
from observation import read_observation


class StudyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.results = self.root / "results"
        self.results.mkdir()
        for module in (study, result_paths):
            change = patch.multiple(module, PROJECT=self.root, RESULTS=self.results)
            change.start()
            self.addCleanup(change.stop)

    def make_sources(self):
        for i, source in enumerate(study.SOURCES):
            name = study.source_name(source)
            folder = self.results / name
            folder.mkdir()
            schema = dict(horizon_ms=100, action=list(range(7)), source_root=source)
            (folder / "schema.json").write_text(json.dumps(schema))
            images = self.root / "data" / name
            images.mkdir(parents=True)
            Image.new("RGB", (4, 2), "red").save(images / "top.png")
            Image.new("RGB", (4, 2), "blue").save(images / "bottom.png")
            for j, split in enumerate(("train", "val", "test")):
                with (folder / f"{split}.jsonl").open("w") as stream:
                    for k in range(2):
                        t = 1000 * (i + 1) + j * 10 + k
                        row = dict(session=f"{split}-{k}", t_ns=t, image="top.png",
                                   action=[i + j * 100 + k] * 7, instruction=source)
                        if source != "old":
                            row.update(image_secondary="bottom.png", secondary_t_ns=t - 1)
                        print(json.dumps(row), file=stream)

    def test_plans_images_and_pairs(self):
        self.make_sources()
        episodes = {}
        for name in study.EXPERIMENTS:
            study.build_indexes(name)
            folder = study.split_dir(name)
            sessions = study.read_json(folder / "sessions_by_split.json")
            if name.startswith("holdout-"):
                obj = name.split("-")[1]
                for split in ("train", "val"):
                    self.assertFalse(any(s.startswith(obj + "/") for s in sessions[split]))
                self.assertTrue(all(s.startswith(obj + "/") for s in sessions["test"]))
            stats = study.read_json(folder / "dataset_statistics.json")
            self.assertLess(max(stats["real_arm"]["action"]["q99"]), 10)
            for split in study.split_plan(name):
                if not split.startswith("test"):
                    continue
                report = evaluate(folder, folder, lambda image, task: np.zeros(7), 0, split)
                episodes[name, split] = report["by_session"]
                self.assertEqual(len(report["by_session"]), len(sessions[split]))
                self.assertEqual(report["frames"], len(sessions[split]))
            if name in ("paired-wrist", "paired-both"):
                row = json.loads((folder / "test.jsonl").read_text().splitlines()[0])
                image = read_observation(result_paths.image_root(folder), row)
                self.assertEqual(image.getpixel((112, 56)), (255, 0, 0))
                lower = (0, 0, 255) if name == "paired-both" else (0, 0, 0)
                self.assertEqual(image.getpixel((112, 168)), lower)

        comparisons = study.paired_results(episodes)
        self.assertEqual(len(comparisons), 14)
        self.assertTrue(all(row["reduction"] == 0 for row in comparisons))
        pair = episodes["paired-both", "test"]["paired/test-0"]
        pair["joint_mae_rad"] -= 2
        self.assertEqual(study.paired_results(episodes)[0]["reduction"], 1)
        pair["frame_hash"] = "different"
        with self.assertRaisesRegex(ValueError, "Test examples differ"):
            study.paired_results(episodes)

    def test_training_resume(self):
        import torch
        from peft import get_peft_model, LoraConfig
        from transformers import LlamaConfig, LlamaForCausalLM, TrainerCallback, TrainingArguments
        from train import FullEpochTrainer
        from training_report import TrainingReport

        class Interrupt(TrainerCallback):
            def on_save(self, args, state, control, **kwargs):
                control.should_training_stop = True

        torch.set_num_threads(1)
        run = self.root / "runs" / "test"
        report = self.results / run.name
        meta = self.root / "meta"
        meta.mkdir()
        for filename in ("dataset_statistics.json", "schema.json"):
            (meta / filename).write_text("{}")
        # A non-divisible epoch with a short batch, 4 + 4 + 3 examples.
        data = [dict(input_ids=[1, i, 2, 3], labels=[-100, i, 2, 3]) for i in range(4, 15)]
        options = TrainingArguments(output_dir=str(run), use_cpu=True, num_train_epochs=3,
                                    per_device_train_batch_size=4, per_device_eval_batch_size=2,
                                    evaluation_strategy="epoch", save_strategy="epoch", logging_steps=1,
                                    prediction_loss_only=True, report_to=[], disable_tqdm=True,
                                    remove_unused_columns=False, label_names=["labels"])

        def trainer(stop):
            torch.manual_seed(42)
            config = LlamaConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1,
                                 num_attention_heads=2, intermediate_size=32)
            model = get_peft_model(LlamaForCausalLM(config), LoraConfig(r=2, target_modules=["q_proj"]))
            callbacks = [TrainingReport(report, {}, meta)]
            if stop:
                callbacks.append(Interrupt())
            return FullEpochTrainer(model=model, args=options, train_dataset=data, callbacks=callbacks,
                                    eval_dataset={"train": data, "val": data[:2], "test": data[2:4],
                                                  "test_paired": data[4:6]})

        trainer(True).train()
        self.assertEqual(study.checkpoint_steps(run), [3])
        trainer(False).train(resume_from_checkpoint=str(run / "checkpoint-3"))
        self.assertEqual(study.checkpoint_steps(run), [3, 6, 9])
        with (report / "metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len([r for r in rows if r["loss"]]), 9)
        for key in ("eval_train_loss", "eval_loss", "eval_test_loss", "eval_test_paired_loss"):
            self.assertEqual([float(r["epoch"]) for r in rows if r[key]], [1, 2, 3])
        best = min((r for r in rows if r["eval_loss"]), key=lambda r: float(r["eval_loss"]))
        self.assertEqual(study.best_checkpoint(run, report), int(best["step"]))
        for step in (3, 6, 9):
            self.assertTrue((run / f"checkpoint-{step}" / "dataset_statistics.json").is_file())
        with Image.open(report / "plots" / "loss.png") as graph:
            graph.verify()


if __name__ == "__main__":
    unittest.main()
