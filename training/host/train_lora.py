#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Host PEFT LoRA trainer.

Two datasets:

- chat lines (``--dataset``): the toy spike, a trigger → XLLAMA-LORA-OK
  marker, trained on every token for ``--steps``;
- rendered tool samples (``--rendered``): the rows
  ``xllama-cli --render-train-samples`` writes (#1173), token ids from the
  base GGUF's own template and tokenizer. The loss is on the assistant turn
  only (the first ``n_prompt`` ids are masked), for ``--epochs`` passes, with
  an optional held-out share read after each epoch, early stopping and a
  learning gate.

Saves an adapter-only directory (adapter_config.json + adapter_model.safetensors)
suitable for llama.cpp convert_lora_to_gguf.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.trainer_callback import ExportableState


MARKER = "XLLAMA-LORA-OK"
SYSTEM = "You are a helpful AI assistant."


def apply_chatml(tokenizer, messages: list[dict[str, str]]) -> str:
    """ChatML string; prefer the model chat template when present."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
    parts: list[str] = []
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    return "".join(parts)


class JsonlChatDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_len: int) -> None:
        self.examples: list[dict[str, torch.Tensor]] = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                msgs = row["messages"]
                # Prepend system like xllama-cli --chat / UI
                if msgs and msgs[0].get("role") != "system":
                    msgs = [{"role": "system", "content": SYSTEM}, *msgs]
                text = apply_chatml(tokenizer, msgs)
                enc = tokenizer(
                    text,
                    truncation=True,
                    max_length=max_len,
                    padding=False,
                    return_tensors=None,
                )
                ids = enc["input_ids"]
                self.examples.append(
                    {
                        "input_ids": torch.tensor(ids, dtype=torch.long),
                        "attention_mask": torch.tensor(
                            enc["attention_mask"], dtype=torch.long
                        ),
                        "labels": torch.tensor(ids, dtype=torch.long),
                    }
                )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.examples[idx]


IGNORE_INDEX = -100  # labels the loss skips (torch CrossEntropyLoss ignore_index)


def is_heldout(tokens: list[int], fraction: float) -> bool:
    """Whether a rendered sample is held out: the SHA-256 of its token ids read
    as a number in [0, 1) is below ``fraction``. The same sample is held out in
    every run, whatever the file order (the device engine's rule,
    device_train_is_heldout, on the rendered text)."""
    if fraction <= 0.0:
        return False
    digest = hashlib.sha256(json.dumps(tokens).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < fraction


class RenderedToolDataset(Dataset):
    """Rows of ``xllama-cli --render-train-samples``: the ids as the console
    tokenizes them, the first ``n_prompt`` masked out of the loss."""

    def __init__(self, rows: list[dict], max_len: int) -> None:
        self.examples: list[dict[str, torch.Tensor]] = []
        for row in rows:
            ids = [int(t) for t in row["tokens"]]
            n_prompt = int(row["n_prompt"])
            if not 0 < n_prompt < len(ids):
                raise SystemExit(f"rendered line {row.get('line')}: n_prompt {n_prompt} of {len(ids)}")
            if len(ids) > max_len:
                # Truncating would cut the assistant turn the sample teaches.
                raise SystemExit(
                    f"rendered line {row.get('line')}: {len(ids)} tokens > --max-seq {max_len}"
                )
            labels = [IGNORE_INDEX] * n_prompt + ids[n_prompt:]
            self.examples.append(
                {
                    "input_ids": torch.tensor(ids, dtype=torch.long),
                    "attention_mask": torch.ones(len(ids), dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.examples[idx]


def collate_rendered(pad_id: int):
    """Right-pads a batch: ids with ``pad_id``, labels with IGNORE_INDEX."""

    def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        width = max(len(b["input_ids"]) for b in batch)

        def pad(key: str, value: int) -> torch.Tensor:
            out = torch.full((len(batch), width), value, dtype=torch.long)
            for i, b in enumerate(batch):
                out[i, : len(b[key])] = b[key]
            return out

        return {
            "input_ids": pad("input_ids", pad_id),
            "attention_mask": pad("attention_mask", 0),
            "labels": pad("labels", IGNORE_INDEX),
        }

    return collate


def read_rendered(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"empty rendered dataset: {path}")
    return rows


def resolve_model_dir(model: str, cache_dir: Path | None) -> str:
    """Prefer a local HF snapshot under cache_dir when model looks like a hub id."""
    p = Path(model)
    if p.is_dir() and (p / "config.json").is_file():
        return str(p.resolve())

    if cache_dir and cache_dir.is_dir():
        # HuggingFace hub cache layout: models--org--name/snapshots/<hash>/
        safe = "models--" + model.replace("/", "--")
        snaps = cache_dir / safe / "snapshots"
        if snaps.is_dir():
            candidates = sorted(snaps.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
            for c in candidates:
                if (c / "config.json").is_file() and (
                    (c / "model.safetensors").is_file()
                    or (c / "pytorch_model.bin").is_file()
                ):
                    print(f"using local snapshot: {c}", file=sys.stderr)
                    return str(c.resolve())
    return model


def pick_target_modules(model) -> list[str]:
    names = {n.split(".")[-1] for n, _ in model.named_modules()}
    preferred = ["q_proj", "k_proj", "v_proj", "o_proj"]
    found = [m for m in preferred if m in names]
    if found:
        return found
    # Fallback common Linear names
    for cand in (["query_key_value"], ["c_attn"], ["Wqkv"]):
        if all(c in names for c in cand):
            return cand
    raise SystemExit(f"could not infer LoRA target modules; sample names: {sorted(names)[:40]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model",
        default="HuggingFaceTB/SmolLM2-360M-Instruct",
        help="HF model id or local directory",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="HF hub cache root (e.g. repo cache_dir/) to avoid re-download",
    )
    data = ap.add_mutually_exclusive_group(required=True)
    data.add_argument("--dataset", type=Path, help="chat JSONL (the marker spike)")
    data.add_argument(
        "--rendered", type=Path, help="rows of xllama-cli --render-train-samples"
    )
    ap.add_argument("--out", type=Path, required=True, help="adapter output directory")
    ap.add_argument("--max-seq", type=int, default=256)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument(
        "--target-modules",
        help="comma-separated module names to adapt (default: attention q/k/v/o by name)",
    )
    ap.add_argument("--epochs", type=int, default=1, help="passes over --rendered")
    ap.add_argument("--holdout-fraction", type=float, default=0.0)
    ap.add_argument("--early-stop-patience", type=int, default=0)
    ap.add_argument("--min-heldout-loss-decrease", type=float, default=0.0)
    ap.add_argument(
        "--checkpoint-steps", type=int, default=10,
        help="--rendered: save a resumable checkpoint every N optimizer steps",
    )
    ap.add_argument(
        "--resume", action="store_true",
        help="--rendered: continue the run in --out from its last complete checkpoint",
    )
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    model_ref = resolve_model_dir(args.model, args.cache_dir)
    print(f"loading model: {model_ref}", file=sys.stderr)

    tokenizer = AutoTokenizer.from_pretrained(model_ref, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_ref,
        dtype=torch.float32,
        trust_remote_code=False,
    )
    model.config.use_cache = False

    if args.target_modules:
        targets = [t for t in args.target_modules.split(",") if t]
        names = {n.split(".")[-1] for n, _ in model.named_modules()}
        missing = [t for t in targets if t not in names]
        if missing:
            raise SystemExit(f"target modules not in the model: {missing}")
    else:
        targets = pick_target_modules(model)
    print(f"LoRA targets: {targets}", file=sys.stderr)
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        target_modules=targets,
        bias="none",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    if args.rendered:
        return train_rendered(args, model, tokenizer)

    ds = JsonlChatDataset(args.dataset, tokenizer, args.max_seq)
    if len(ds) == 0:
        raise SystemExit(f"empty dataset: {args.dataset}")

    # Repeat dataset so small JSONL still covers --steps
    repeats = max(1, (args.steps * args.grad_accum) // max(1, len(ds)) + 1)
    train_ds = ds
    if repeats > 1:
        from torch.utils.data import ConcatDataset

        train_ds = ConcatDataset([ds] * repeats)

    args.out.mkdir(parents=True, exist_ok=True)
    targs = TrainingArguments(
        output_dir=str(args.out / "trainer_state"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.steps,
        learning_rate=args.lr,
        logging_steps=10,
        save_steps=args.steps + 1,  # never mid-save full trainer ckpt
        save_total_limit=1,
        report_to=[],
        seed=args.seed,
        bf16=False,
        fp16=False,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,  # CPU-only host; avoid pin_memory warning
    )
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        data_collator=collator,
    )
    trainer.train()

    # Adapter-only export (what convert_lora_to_gguf expects)
    model.save_pretrained(str(args.out))
    tokenizer.save_pretrained(str(args.out))

    # Ensure base_model_name_or_path is a usable id for convert tooling
    cfg_path = args.out / "adapter_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not cfg.get("base_model_name_or_path") or Path(str(cfg["base_model_name_or_path"])).is_dir():
            cfg["base_model_name_or_path"] = args.model
            cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    print(f"adapter saved to {args.out}", file=sys.stderr)
    print(f"marker target: {MARKER}", file=sys.stderr)
    return 0


RUN_FILE = "run.json"  # the run's fingerprint and base loss, in --out
STATE_DIR = "trainer_state"  # checkpoint-<step>/ directories, in --out
BEST_DIR = "best"  # the adapter of the epoch with the lowest held-out loss


def write_json_atomic(path: Path, doc: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_fingerprint(args: argparse.Namespace, rendered_sha: str) -> dict:
    """What a resumed run must share with the run it continues: the data and
    every setting that changes the optimisation."""
    return {
        "rendered_sha256": rendered_sha,
        "model": str(args.model),
        "rank": args.rank,
        "alpha": args.alpha,
        "lr": args.lr,
        "epochs": args.epochs,
        "max_seq": args.max_seq,
        "seed": args.seed,
        "grad_accum": args.grad_accum,
        "target_modules": args.target_modules or "",
        "holdout_fraction": args.holdout_fraction,
        "early_stop_patience": args.early_stop_patience,
        "checkpoint_steps": args.checkpoint_steps,
    }


def last_complete_checkpoint(state_dir: Path) -> Path | None:
    """The newest checkpoint-<step>/ that holds trainer_state.json, which the
    Trainer writes last: a checkpoint cut short has none, and resuming from it
    would silently start over. Incomplete ones newer than it are removed, so
    checkpoint rotation never keeps them in place of a complete one."""
    if not state_dir.is_dir():
        return None
    steps = sorted(
        (int(d.name.split("-", 1)[1]), d)
        for d in state_dir.iterdir()
        if d.is_dir() and d.name.startswith("checkpoint-") and d.name.split("-", 1)[1].isdigit()
    )
    while steps and not (steps[-1][1] / "trainer_state.json").is_file():
        print(f"removing incomplete checkpoint {steps[-1][1].name}", file=sys.stderr)
        shutil.rmtree(steps.pop()[1])
    return steps[-1][1] if steps else None


class HeldoutTracker(TrainerCallback, ExportableState):
    """Held-out readings at the end of each epoch: keeps the adapter of the
    lowest one in BEST_DIR, stops after ``patience`` epochs without a lower
    one, and asks for a checkpoint after every reading, so a resumed run knows
    the best epoch and the patience count. Its attributes are saved in each
    checkpoint (ExportableState) and rebuilt from them on resume, which is why
    it holds only JSON values; the model comes with each event."""

    def __init__(self, best_dir: str = "", patience: int = 0, loss_base: float = float("inf")):
        self.best_dir = best_dir
        self.patience = patience
        self.best_loss = loss_base  # an epoch must beat the base to count
        self.best_step = 0  # 0: no epoch beat the base yet
        self.stale = 0  # readings since the last lower one

    def state(self) -> dict:
        return {
            "args": {"best_dir": self.best_dir, "patience": self.patience},
            "attributes": {
                "best_loss": self.best_loss,
                "best_step": self.best_step,
                "stale": self.stale,
            },
        }

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        if state.global_step == 0 or not metrics or "eval_loss" not in metrics:
            return control  # the base's reading, before training
        loss = float(metrics["eval_loss"])
        if loss < self.best_loss:
            self.best_loss, self.best_step, self.stale = loss, state.global_step, 0
            best = Path(self.best_dir)
            tmp = best.with_name(best.name + ".tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            model.save_pretrained(str(tmp))
            shutil.rmtree(best, ignore_errors=True)
            tmp.replace(best)
        else:
            self.stale += 1
            if self.patience and self.stale >= self.patience:
                control.should_training_stop = True
        control.should_save = True
        return control


def train_rendered(args: argparse.Namespace, model, tokenizer) -> int:
    """Tool samples: loss on the assistant turn, optional held-out reading,
    checkpoints every ``--checkpoint-steps`` optimizer steps (``--resume``)."""
    rendered_bytes = args.rendered.read_bytes()
    rows = read_rendered(args.rendered)
    held = [r for r in rows if is_heldout(r["tokens"], args.holdout_fraction)]
    train = [r for r in rows if not is_heldout(r["tokens"], args.holdout_fraction)]
    if not train:
        raise SystemExit("every rendered sample is held out")
    if (args.early_stop_patience or args.min_heldout_loss_decrease) and not held:
        raise SystemExit("early stopping and the learning gate need a held-out sample")
    train_ds = RenderedToolDataset(train, args.max_seq)
    eval_ds = RenderedToolDataset(held, args.max_seq) if held else None
    target_tokens = sum(len(r["tokens"]) - int(r["n_prompt"]) for r in train)
    print(
        f"rendered: {len(train)} train, {len(held)} held out, {target_tokens} target tokens",
        file=sys.stderr,
    )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    args.out.mkdir(parents=True, exist_ok=True)
    run_path = args.out / RUN_FILE
    state_dir = args.out / STATE_DIR
    fingerprint = run_fingerprint(args, hashlib.sha256(rendered_bytes).hexdigest())
    resume_from = None
    run: dict = {"fingerprint": fingerprint}
    if args.resume:
        if not run_path.is_file():
            raise SystemExit(f"--resume: no run to resume in {args.out}")
        run = json.loads(run_path.read_text(encoding="utf-8"))
        if run.get("fingerprint") != fingerprint:
            changed = sorted(
                k for k in fingerprint if run.get("fingerprint", {}).get(k) != fingerprint[k]
            )
            raise SystemExit(f"--resume: this run differs from the one in {args.out}: {changed}")
        resume_from = last_complete_checkpoint(state_dir)
        print(f"resuming from {resume_from or 'the start (no complete checkpoint)'}", file=sys.stderr)
    elif run_path.exists() or state_dir.exists():
        raise SystemExit(f"{args.out} holds a run: pass --resume, or remove it to start over")
    write_json_atomic(run_path, run)

    targs = TrainingArguments(
        output_dir=str(state_dir),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=10,
        eval_strategy="epoch" if eval_ds is not None else "no",
        # Optimizer, scheduler and RNG state too, so a resumed run continues on
        # the same batches; the tracker adds one after each held-out reading.
        save_strategy="steps",
        save_steps=args.checkpoint_steps,
        save_total_limit=2,
        restore_callback_states_from_checkpoint=True,
        report_to=[],
        seed=args.seed,
        bf16=False,
        fp16=False,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collate_rendered(pad_id),
    )
    heldout: dict[str, object] = {}
    if eval_ds is not None:
        if "loss_base" not in run:
            run["loss_base"] = trainer.evaluate()["eval_loss"]
            write_json_atomic(run_path, run)
        heldout["loss_base"] = run["loss_base"]
        trainer.add_callback(
            HeldoutTracker(str(args.out / BEST_DIR), args.early_stop_patience, run["loss_base"])
        )
    trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)

    adapter_files = ("adapter_config.json", "adapter_model.safetensors")
    if eval_ds is not None:
        tracker = next(c for c in trainer.callback_handler.callbacks if isinstance(c, HeldoutTracker))
        heldout["loss_by_epoch"] = [
            e["eval_loss"] for e in trainer.state.log_history if "eval_loss" in e
        ]
        heldout["best_step"] = tracker.best_step
        if tracker.best_step == 0:
            raise SystemExit(
                f"learning: no epoch lowered the held-out loss below the base's "
                f"({run['loss_base']:.4f}); no adapter written"
            )
        heldout["loss_trained"] = tracker.best_loss
    metrics = {
        "train_samples": len(train),
        "heldout_samples": len(held),
        "target_tokens": target_tokens,
        "epochs_run": trainer.state.epoch,
        "global_step": trainer.state.global_step,
        "resumed_from": resume_from.name if resume_from else None,
        "heldout": heldout,
    }
    write_json_atomic(args.out / "metrics.json", metrics)
    if args.min_heldout_loss_decrease > 0:
        gained = float(heldout["loss_base"]) - float(heldout["loss_trained"])
        if gained < args.min_heldout_loss_decrease:
            raise SystemExit(
                f"learning: held-out loss fell {gained:.4f} nats per token, "
                f"less than {args.min_heldout_loss_decrease}; no adapter written"
            )
    if eval_ds is not None:
        # The best epoch's weights, not the last epoch's.
        for name in adapter_files:
            shutil.copy(args.out / BEST_DIR / name, args.out / name)
    else:
        model.save_pretrained(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    print(f"adapter saved to {args.out}; held-out {heldout}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
