#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""train_lora.py --rendered: the loss mask, the held-out share and the
checkpoints a run resumes from, without ML dependencies (torch is stood in for
by plain lists, the Trainer's events by plain objects)."""

import argparse
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]


def load_trainer():
    torch = types.ModuleType("torch")
    torch.long = "long"
    torch.float32 = "float32"
    torch.Tensor = list
    torch.tensor = lambda values, dtype=None: list(values)
    torch.ones = lambda n, dtype=None: [1] * n
    data = types.ModuleType("torch.utils.data")
    data.Dataset = object
    peft = types.ModuleType("peft")
    for name in ("LoraConfig", "TaskType", "get_peft_model"):
        setattr(peft, name, Mock())
    transformers = types.ModuleType("transformers")
    for name in ("AutoModelForCausalLM", "AutoTokenizer", "DataCollatorForLanguageModeling",
                 "Trainer", "TrainingArguments"):
        setattr(transformers, name, Mock())
    transformers.TrainerCallback = type("TrainerCallback", (), {})
    trainer_callback = types.ModuleType("transformers.trainer_callback")
    trainer_callback.ExportableState = type("ExportableState", (), {})
    modules = {"torch": torch, "torch.utils": types.ModuleType("torch.utils"),
               "torch.utils.data": data, "peft": peft, "transformers": transformers,
               "transformers.trainer_callback": trainer_callback}
    spec = importlib.util.spec_from_file_location(
        "host_train_lora_rendered", ROOT / "training/host/train_lora.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module


class RenderedSampleTests(unittest.TestCase):
    def setUp(self):
        self.trainer = load_trainer()

    def test_the_prompt_ids_are_masked_out_of_the_loss(self):
        ds = self.trainer.RenderedToolDataset(
            [{"line": 1, "tokens": [5, 6, 7, 8, 9], "n_prompt": 3}], max_len=8)
        ex = ds[0]
        self.assertEqual(ex["input_ids"], [5, 6, 7, 8, 9])
        self.assertEqual(ex["labels"], [-100, -100, -100, 8, 9])
        self.assertEqual(ex["attention_mask"], [1] * 5)

    def test_a_sample_with_no_target_or_too_long_is_refused(self):
        for row, max_len in (({"line": 2, "tokens": [1, 2], "n_prompt": 2}, 8),
                             ({"line": 3, "tokens": [1, 2], "n_prompt": 0}, 8),
                             ({"line": 4, "tokens": [1, 2, 3], "n_prompt": 1}, 2)):
            with self.assertRaises(SystemExit) as caught:
                self.trainer.RenderedToolDataset([row], max_len=max_len)
            self.assertIn(f"line {row['line']}", str(caught.exception))

    def test_the_held_out_share_is_fixed_by_the_token_ids(self):
        rows = [[i, i + 1, i + 2] for i in range(400)]
        held = [r for r in rows if self.trainer.is_heldout(r, 0.25)]
        self.assertEqual(held, [r for r in rows if self.trainer.is_heldout(r, 0.25)])
        self.assertTrue(60 < len(held) < 140, len(held))
        self.assertFalse(any(self.trainer.is_heldout(r, 0.0) for r in rows))
        self.assertTrue(set(map(tuple, held)) <= {
            tuple(r) for r in rows if self.trainer.is_heldout(r, 0.5)})



class FakeModel:
    """Saves an adapter the way PeftModel.save_pretrained does, tagged."""

    def __init__(self):
        self.tag = "epoch-1"

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True)
        Path(path, "adapter_model.safetensors").write_text(self.tag)


class Control:
    should_save = False
    should_training_stop = False


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.trainer = load_trainer()
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp))

    def checkpoint(self, step, complete=True):
        d = self.tmp / f"checkpoint-{step}"
        d.mkdir()
        if complete:
            (d / "trainer_state.json").write_text("{}")
        return d

    def test_resume_skips_and_removes_a_checkpoint_cut_short(self):
        self.assertIsNone(self.trainer.last_complete_checkpoint(self.tmp / "none"))
        self.checkpoint(10)
        good = self.checkpoint(20)
        cut = self.checkpoint(30, complete=False)
        (self.tmp / "checkpoint-x").mkdir()
        self.assertEqual(self.trainer.last_complete_checkpoint(self.tmp), good)
        self.assertFalse(cut.exists())
        # Step order, not name order: checkpoint-100 is newer than checkpoint-20.
        self.assertEqual(self.trainer.last_complete_checkpoint(self.tmp), good)
        newest = self.checkpoint(100)
        self.assertEqual(self.trainer.last_complete_checkpoint(self.tmp), newest)

    def test_a_run_resumes_only_with_the_same_data_and_settings(self):
        args = argparse.Namespace(
            model="m", rank=16, alpha=32, lr=2e-4, epochs=2, max_seq=1024, seed=42,
            grad_accum=4, target_modules="q_proj", holdout_fraction=0.1,
            early_stop_patience=1, checkpoint_steps=10)
        base = self.trainer.run_fingerprint(args, "sha-a")
        self.assertEqual(base, self.trainer.run_fingerprint(args, "sha-a"))
        self.assertNotEqual(base, self.trainer.run_fingerprint(args, "sha-b"))
        args.lr = 1e-4
        self.assertNotEqual(base, self.trainer.run_fingerprint(args, "sha-a"))
        json.dumps(base)  # it is stored in run.json

    def test_the_tracker_keeps_the_best_epoch_and_stops_on_patience(self):
        best = self.tmp / "best"
        tracker = self.trainer.HeldoutTracker(str(best), patience=1, loss_base=1.3)
        model = FakeModel()
        state = argparse.Namespace(global_step=0)
        control = Control()
        # The base's own reading, before training, changes nothing.
        tracker.on_evaluate(None, state, control, metrics={"eval_loss": 1.3}, model=model)
        self.assertFalse(control.should_save or best.exists())

        state.global_step = 54
        tracker.on_evaluate(None, state, control, metrics={"eval_loss": 0.4}, model=model)
        self.assertTrue(control.should_save)  # a checkpoint follows every reading
        self.assertEqual((best / "adapter_model.safetensors").read_text(), "epoch-1")
        self.assertEqual((tracker.best_step, tracker.best_loss), (54, 0.4))

        # A resumed run rebuilds the tracker from its saved state.
        saved = tracker.state()
        tracker = self.trainer.HeldoutTracker(**saved["args"])
        for name, value in saved["attributes"].items():
            setattr(tracker, name, value)

        model.tag = "epoch-2"
        state.global_step = 108
        control = Control()
        tracker.on_evaluate(None, state, control, metrics={"eval_loss": 0.5}, model=model)
        self.assertTrue(control.should_training_stop)
        self.assertEqual((best / "adapter_model.safetensors").read_text(), "epoch-1")
        self.assertEqual(tracker.best_step, 54)

    def test_no_epoch_below_the_base_leaves_no_best(self):
        tracker = self.trainer.HeldoutTracker(str(self.tmp / "best"), patience=0, loss_base=0.2)
        state = argparse.Namespace(global_step=10)
        tracker.on_evaluate(None, state, Control(), metrics={"eval_loss": 0.3}, model=FakeModel())
        self.assertEqual(tracker.best_step, 0)
        self.assertFalse((self.tmp / "best").exists())


if __name__ == "__main__":
    unittest.main()
