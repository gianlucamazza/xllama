#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""train_lora.py --rendered: the loss mask and the held-out share, without ML
dependencies (torch is stood in for by plain lists)."""

import importlib.util
import sys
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
                 "EarlyStoppingCallback", "Trainer", "TrainingArguments"):
        setattr(transformers, name, Mock())
    modules = {"torch": torch, "torch.utils": types.ModuleType("torch.utils"),
               "torch.utils.data": data, "peft": peft, "transformers": transformers}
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


if __name__ == "__main__":
    unittest.main()
