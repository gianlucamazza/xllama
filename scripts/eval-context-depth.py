#!/usr/bin/env python3
"""Recall against prompt depth: what a model still finds in a long prompt (#816).

Builds texts that hold ten known facts, asks for each of them and applies the
pass rule of docs/superpowers/specs/2026-12-31-context-depth-eval-design.md. A
host result only screens: the recall behind a catalogue n_ctx raise comes from
Series S (run --api).

Usage:
  ./scripts/eval-context-depth.py fetch
  ./scripts/eval-context-depth.py build --model lfm25-350m --gguf <file.gguf> \
      --server <llama-server> --n-ctx 8192 --out <fixture.jsonl>
  ./scripts/eval-context-depth.py run --fixture <fixture.jsonl> --gguf <file.gguf> \
      --server <llama-server> --hardware <label> --out <rows.jsonl>
  XLLAMA_API_TOKEN=... ./scripts/eval-context-depth.py run --fixture <fixture.jsonl> \
      --api http://<ip>:11434 --hardware <label> --out <rows.jsonl>
  ./scripts/eval-context-depth.py report <rows.jsonl>...

A fixture is one model, thinking mode, window and condition, and has its own
rows file. A stopped run continues when the same command runs again. The API
token, when the console asks for one, comes from the environment only.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import context_depth as cd  # noqa: E402
from eval_datasets import DEFAULT_CACHE, EvalError, dataset_path, fetch, sha256_file  # noqa: E402
from think_split import split_think  # noqa: E402

SPEC_PATH = ROOT / "bench/eval/context-depth.json"
MANIFEST_PATH = ROOT / "uwp/models/manifest.json"
CONDITIONS = ("long", "short", "absent", "single")
ATTEMPTS = 3  # the first one and two retries
TIMEOUT_S = 3600
WARMUP_TOKENS = 8
# One slot, no prompt cache in RAM, and the full SWA cache xllama uses.
SERVER_ARGS = ["-np", "1", "-t", "8", "--swa-full", "-cms", "256", "-ctxcp", "32", "-cram", "0"]


# --- Server -------------------------------------------------------------------


def http_json(url: str, body: dict | None = None, token: str | None = None,
              timeout: float = TIMEOUT_S) -> dict:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        with e:
            raise OSError(f"HTTP {e.code}: {e.read()[:200]!r}") from None
    except http.client.HTTPException as e:  # a reply cut halfway
        raise OSError(f"{type(e).__name__}: {e}") from e


@contextlib.contextmanager
def llama_server(binary: Path, gguf: Path, n_ctx: int, log: Path) -> Iterator[str]:
    """Start llama-server on a free local port; always stop it."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with log.open("w") as out:
        proc = subprocess.Popen([str(binary), "-m", str(gguf), "-c", str(n_ctx), "--host",
                                 "127.0.0.1", "--port", str(port), *SERVER_ARGS],
                                stdout=out, stderr=subprocess.STDOUT)
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise EvalError(f"llama-server exited with {proc.returncode}; see {log}")
                try:
                    http_json(url + "/health", timeout=5)
                    break
                except (OSError, ValueError):
                    time.sleep(1)
            else:
                raise EvalError(f"llama-server is not ready after 300 s; see {log}")
            yield url
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def tokenizer(url: str) -> cd.Count:
    def count(text: str) -> int:
        body = {"content": text, "add_special": True, "parse_special": True}
        return len(http_json(url + "/tokenize", body)["tokens"])
    return count


# --- Fixtures -----------------------------------------------------------------


def shipped_thinking(spec: dict, model: str) -> str:
    return "on" if "on" in spec["models"][model]["prompts"] else "off"


def catalogue_sha256(model: str) -> str:
    """The pin of the model file the app downloads for |model|."""
    entries = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["models"]
    files = next(m["files"] for m in entries if m["name"] == model)
    return next(f["sha256"] for f in files if f["filename"].endswith(".gguf"))


def build_fixture(spec: dict, corpus: Path, gguf: Path, model: str, thinking: str, n_ctx: int,
                  condition: str, count: cd.Count, out: Path) -> None:
    prompt = spec["models"][model]["prompts"][thinking]
    budget = cd.prompt_budget(n_ctx, prompt["n_predict"])
    if condition in ("short", "absent"):
        budget = min(budget, spec["short_tokens"])
    lines = [{"schema": 1, "spec_sha256": sha256_file(SPEC_PATH), "model": model,
              "gguf_sha256": sha256_file(gguf), "thinking": thinking, "n_ctx": n_ctx,
              "condition": condition, "seed": spec["seed"]}]
    for text in range(spec["texts"]):
        facts = cd.facts_for(spec, text)
        sentences = cd.filler(spec, corpus, text)
        if condition == "absent":
            cases = [([dataclasses.replace(f, sentence=f.neutral) if f is asked else f
                       for f in facts], [asked]) for asked in facts]
        elif condition == "single":
            only = [dataclasses.replace(cd.sampled_fact(spec, text), others=())]
            cases = [(only, only)]
        else:
            cases = [(facts, facts)]
        for placed, asked in cases:
            doc = cd.build_document(spec, prompt, sentences, placed, budget, count,
                                    check_depth=condition in ("long", "single"))
            lines.append({
                "text": text, "document": doc.text, "document_tokens": doc.tokens,
                "questions": [{
                    "id": f.id, "kind": f.kind, "depth": f.depth,
                    "actual_depth": round(doc.actual_depth[f.id], 4), "question": f.question,
                    "expected": f.expected, "others": f.others,
                    "prompt_tokens": count(cd.render(spec, prompt, doc.text, f.question)),
                } for f in asked]})
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    part.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines),
                    encoding="utf-8")
    part.replace(out)


def load_fixture(spec: dict, path: Path) -> tuple[dict, list[dict]]:
    with path.open(encoding="utf-8") as f:
        header, *docs = [json.loads(line) for line in f]
    if header["spec_sha256"] != sha256_file(SPEC_PATH):
        raise EvalError(f"{path} was built from another version of {SPEC_PATH.name}; build it again")
    if header["model"] not in spec["models"]:
        raise EvalError(f"{path}: unknown model {header['model']}")
    return header, docs


# --- Runs ---------------------------------------------------------------------


def whole_lines(path: Path) -> bytes:
    """The rows file without the line a killed run left unfinished."""
    data = path.read_bytes()
    return data[:data.rfind(b"\n") + 1]


class RowLog:
    """The rows file: appends one flushed line at a time and knows what is done."""

    def __init__(self, path: Path, identity: dict):
        self.path, self.identity = path, identity
        self.done: set[tuple[str, str]] = set()
        if path.is_file():
            whole = whole_lines(path)
            for line in whole.splitlines():
                row = json.loads(line)
                for key, value in identity.items():
                    if row[key] != value:
                        raise EvalError(f"{path} holds another run: {key} is {row[key]}, not {value}")
                if row["status"] == "ok":
                    self.done.add((row["arm"], row["fact_id"]))
            if len(whole) != path.stat().st_size:  # killed while writing
                with path.open("r+b") as f:
                    f.truncate(len(whole))
        path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, row: dict) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        if row["status"] == "ok":
            self.done.add((row["arm"], row["fact_id"]))


class Run:
    """What the host and the console runs share: rows, retries and scoring."""

    def __init__(self, spec: dict, fixture: Path, url: str, hardware: str, out: Path,
                 target: str, server_args: list[str] | None = None):
        self.spec, self.url = spec, url.rstrip("/")
        self.header, self.docs = load_fixture(spec, fixture)
        self.prompt = spec["models"][self.header["model"]]["prompts"][self.header["thinking"]]
        self.log = RowLog(out, {
            "fixture_sha256": sha256_file(fixture), "gguf_sha256": self.header["gguf_sha256"],
            "hardware": hardware, "target": target})
        self.common = {
            "run_id": uuid.uuid4().hex, **self.log.identity,
            **{k: self.header[k] for k in ("spec_sha256", "model", "thinking", "condition", "seed")},
            # The console does not report the hash of the file it loaded.
            "gguf_checked": target != "lan-api",
            "requested_n_ctx": self.header["n_ctx"], "server_args": server_args,
        }

    def pending(self, doc: dict, arm: str) -> list[dict]:
        return [q for q in doc["questions"] if (arm, q["id"]) not in self.log.done]

    def ask(self, doc: dict, q: dict, arm: str, send) -> None:
        """|send|() -> reply fields. A failure is recorded and retried, never scored."""
        for attempt in range(1, ATTEMPTS + 1):
            row = {**self.common, "arm": arm, "text": doc["text"], "fact_id": q["id"],
                   "kind": q["kind"], "depth": q["depth"], "actual_depth": q["actual_depth"],
                   "document_tokens": doc["document_tokens"], "expected": q["expected"],
                   "others": q["others"], "attempt": attempt}
            start = time.monotonic()
            try:
                reply = send()
                if arm == "reused" and reply["cached_tokens"] == 0:
                    raise ValueError("the document prefix was not reused")
                if arm == "cold" and reply["cached_tokens"] != 0:
                    raise ValueError("a cold question reused tokens")
                if not isinstance(reply["answer"], str):
                    raise TypeError("the answer is not text")
            except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
                self.log.add({**row, "status": "error", "error": f"{type(e).__name__}: {e}"[:200],
                              "correct": False, "confused": False})
                continue
            if reply["prompt_tokens"] != q["prompt_tokens"]:
                raise EvalError(f"{q['id']}: the server counts {reply['prompt_tokens']} prompt "
                                f"tokens, the fixture {q['prompt_tokens']}")
            correct, confused = cd.score(q["kind"], q["expected"], q["others"], reply["answer"],
                                         reply["finish"])
            self.log.add({**row, "status": "ok", **reply, "correct": correct, "confused": confused,
                          "seconds": round(time.monotonic() - start, 2)})
            return
        # Three failures: one bad question, or a server that is gone?
        try:
            http_json(self.url + "/health", timeout=30)
        except (OSError, ValueError) as e:
            raise EvalError(f"{self.url} does not answer ({e}); run again to continue") from e


def run_host(spec: dict, fixture: Path, gguf: Path, url: str, hardware: str, out: Path,
             cold: str = "check", server_args: list[str] | None = None) -> None:
    run = Run(spec, fixture, url, hardware, out, "llama-server", server_args)
    if sha256_file(gguf) != run.header["gguf_sha256"]:
        raise EvalError(f"{gguf} is not the model the fixture was built with")
    try:
        props = http_json(run.url + "/props", timeout=30)
    except (OSError, ValueError) as e:
        raise EvalError(f"{run.url} does not answer: {e}") from e
    n_ctx = props["default_generation_settings"]["n_ctx"]
    if n_ctx < run.header["n_ctx"]:
        raise EvalError(f"the server opened {n_ctx} tokens, the fixture needs {run.header['n_ctx']}")
    run.common.update(n_ctx=run.header["n_ctx"], effective_n_ctx=n_ctx,
                      server_version=props.get("build_info"))

    def complete(prompt: str, n_predict: int, cache: bool) -> dict:
        return http_json(run.url + "/completion", {
            "prompt": prompt, "n_predict": n_predict, "cache_prompt": cache,
            # xllama's greedy path has no other stage (sampler_chain.h). Say so: the
            # server's defaults come from the environment and the GGUF metadata too.
            "temperature": 0, "samplers": ["temperature"], "repeat_penalty": 1.0, "mirostat": 0,
            "stop": ["<|im_end|>"]})

    def question(doc: dict, q: dict, cache: bool) -> dict:
        r = complete(cd.render(spec, run.prompt, doc["document"], q["question"]),
                     run.prompt["n_predict"], cache)
        cached = r["timings"]["cache_n"]
        reasoning, answer = split_think(r["content"], opened=run.prompt["opened"])
        return {"answer": answer, "reasoning_chars": len(reasoning),
                "finish": "length" if r["stop_type"] == "limit" else "stop",
                "prompt_tokens": r["timings"]["prompt_n"] + cached, "cached_tokens": cached,
                "output_tokens": r["tokens_predicted"]}

    before = spec["user_turn"].split("{document}")[0]
    for doc in run.docs:
        primed = False

        def reused(doc=doc) -> dict:
            nonlocal primed
            if not primed:
                complete(run.prompt["head"] + before + doc["document"], 0, True)
            primed = False  # after a failure, prime again
            reply = question(doc, q, True)
            primed = True
            return reply

        for q in run.pending(doc, "reused"):
            run.ask(doc, q, "reused", reused)
        progress(run, doc)
    if run.header["condition"] != "long":
        return
    for doc in run.docs:
        for q in run.pending(doc, "cold"):
            checked = (doc["text"] < spec["cold_texts"]
                       and q["id"] == cd.sampled_fact(spec, doc["text"]).id)
            if q["kind"] == "literal" and (cold == "all" or checked):
                run.ask(doc, q, "cold", lambda: question(doc, q, False))


def run_api(spec: dict, fixture: Path, url: str, hardware: str, out: Path) -> None:
    """The literal questions through the LAN API, as xllama serves them."""
    run = Run(spec, fixture, url, hardware, out, "lan-api")
    model, token = run.header["model"], os.environ.get("XLLAMA_API_TOKEN")
    if run.header["condition"] != "long" or run.header["thinking"] != shipped_thinking(spec, model):
        raise EvalError("--api takes a long fixture with the model's shipped thinking mode")

    def chat(user: str, max_tokens: int) -> dict:
        return http_json(run.url + "/v1/chat/completions", {
            "model": model, "max_tokens": max_tokens, "temperature": 0, "stream": False,
            "messages": [{"role": "system", "content": spec["system"]},
                         {"role": "user", "content": user}]}, token)

    try:
        chat("Hello.", WARMUP_TOKENS)
        # Not /v1/models: for a model that is not resident it reports the catalogue
        # window, which the trained context may cut.
        resident = http_json(run.url + "/api/ps", token=token)["models"]
    except (OSError, ValueError, KeyError) as e:
        raise EvalError(f"{run.url}: cannot load {model}: {e}") from e
    if not resident or resident[0]["model"] != model:
        raise EvalError(f"the console holds {resident[0]['model'] if resident else 'no model'}, "
                        f"not {model}; is another client using it?")
    n_ctx = resident[0]["context_length"]
    if n_ctx != run.header["n_ctx"]:
        raise EvalError(f"the console opened {n_ctx} tokens, the fixture needs {run.header['n_ctx']}")
    run.common.update(n_ctx=n_ctx, effective_n_ctx=n_ctx, server_version=None)

    def question(doc: dict, q: dict) -> dict:
        prompt = cd.render(spec, run.prompt, doc["document"], q["question"])
        user = prompt[len(run.prompt["head"]):len(prompt) - len(run.prompt["tail"])]
        r = chat(user, run.prompt["n_predict"])
        choice, usage = r["choices"][0], r["usage"]
        return {"answer": choice["message"]["content"] or "",
                "reasoning_chars": len(choice["message"].get("reasoning_content") or ""),
                "finish": choice["finish_reason"], "prompt_tokens": usage["prompt_tokens"],
                "cached_tokens": usage["prompt_tokens_details"]["cached_tokens"],
                "output_tokens": usage["completion_tokens"]}

    for doc in run.docs:
        for q in run.pending(doc, "served"):
            if q["kind"] == "literal":
                run.ask(doc, q, "served", lambda: question(doc, q))
        progress(run, doc)


def progress(run: Run, doc: dict) -> None:
    print(f"{run.header['model']} {run.header['n_ctx']} {run.header['condition']}: "
          f"text {doc['text']} done", file=sys.stderr, flush=True)


# --- Report -------------------------------------------------------------------


def report(spec: dict, paths: list[Path]) -> None:
    groups: dict[tuple, dict[int, list[dict]]] = {}
    controls: dict[tuple, list[dict]] = {}
    fixtures: dict[tuple, str] = {}
    weights: dict[tuple, str] = {}
    for path in paths:
        for line in whole_lines(path).splitlines():
            r = json.loads(line)
            if r["spec_sha256"] != sha256_file(SPEC_PATH):
                raise EvalError(f"{path} was run with another version of {SPEC_PATH.name}")
            group = (r["model"], r["thinking"], r["hardware"], r["target"])
            if weights.setdefault(group, r["gguf_sha256"]) != r["gguf_sha256"]:
                raise EvalError(f"{path}: a second model file for {group}")
            cell = (*group, r["n_ctx"], r["condition"])
            if fixtures.setdefault(cell, r["fixture_sha256"]) != r["fixture_sha256"]:
                raise EvalError(f"{path}: a second fixture for {cell}")
            if r["condition"] == "long":
                groups.setdefault(group, {}).setdefault(r["n_ctx"], []).append(r)
            else:
                controls.setdefault(group, []).append(r)
    for group in sorted(set(groups) | set(controls)):
        model, thinking, hardware, target = group
        cells = {n: cd.summarize(rows, spec) for n, rows in groups.get(group, {}).items()}
        print(f"## {model}, thinking {thinking}, {hardware}, {target}\n")
        if cells:
            print("| Window | Prompt tokens | Literal | Per depth | 95 % interval | Indirect "
                  "| Confused | Cold changed | Verdict |")
            print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for n, s in sorted(cells.items()):
            prompt = max((r.get("prompt_tokens", 0) for r in groups[group][n]), default=0)
            interval = "-".join(f"{x:.2f}" for x in s["interval"]) if s["interval"] else "none"
            print(f"| {n} | {prompt} | {s['literal']}/{s['asked']} "
                  f"| {' '.join(map(str, s['per_depth']))} | {interval} "
                  f"| {s['indirect']['correct']}/{s['indirect']['asked']} | {s['confused']} "
                  f"| {s['cold_changed']} | {s['verdict']} |")
        if cells and target == "llama-server":
            print(f"\nUseful context: {cd.useful_context(cells, spec['models'][model]['windows'])}")
        for n, s in sorted(cells.items()):
            if s["verdict"] == "needs-cold":
                print(f"\n{n}: a cold answer changed verdict. Repeat its run command with --cold all.")
        shown = cd.summarize(controls.get(group, []), spec)["controls"]
        if shown:
            print("\n| Control | Literal | Indirect | Confused |\n| --- | --- | --- | --- |")
            for name, c in shown.items():
                print(f"| {name} | {c['literal']['correct']}/{c['literal']['asked']} "
                      f"| {c['indirect']['correct']}/{c['indirect']['asked']} "
                      f"| {c['literal']['confused'] + c['indirect']['confused']} |")
        print()


# --- Command line -------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="download the pinned filler corpus")
    b = sub.add_parser("build", help="write the prompts of one cell")
    b.add_argument("--model", required=True)
    b.add_argument("--n-ctx", type=int, required=True)
    b.add_argument("--thinking", choices=("on", "off"), help="default: as the model ships")
    b.add_argument("--condition", choices=CONDITIONS, default="long")
    r = sub.add_parser("run", help="ask the questions of one fixture")
    r.add_argument("--fixture", type=Path, required=True)
    r.add_argument("--api", help="console LAN API base URL, instead of --server and --gguf")
    r.add_argument("--hardware", required=True)
    r.add_argument("--cold", choices=("check", "all"), default="check")
    for p, required in ((b, True), (r, False)):
        p.add_argument("--gguf", type=Path, required=required)
        p.add_argument("--server", type=Path, required=required, help="llama-server at the repo pin")
        p.add_argument("--out", type=Path, required=True)
    sub.add_parser("report", help="tables and verdicts").add_argument("rows", type=Path, nargs="+")
    args = ap.parse_args(argv)
    if args.command == "run" and bool(args.api) == bool(args.server and args.gguf):
        ap.error("run needs either --api, or both --server and --gguf")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # SIGTERM runs the finally blocks, so the server this script started stops too.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        spec = cd.load_spec(SPEC_PATH)
        if args.command == "fetch":
            fetch(spec, args.cache)
        elif args.command == "report":
            report(spec, args.rows)
        elif args.command == "build":
            if args.model not in spec["models"]:
                raise EvalError(f"unknown model {args.model}; one of {', '.join(spec['models'])}")
            thinking = args.thinking or shipped_thinking(spec, args.model)
            if thinking not in spec["models"][args.model]["prompts"]:
                raise EvalError(f"{args.model} has no thinking {thinking} mode")
            if sha256_file(args.gguf) != catalogue_sha256(args.model):
                raise EvalError(f"{args.gguf} is not the file the catalogue pins for {args.model}")
            corpus = dataset_path(spec, "scifact-corpus", args.cache)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            # Only the tokenizer is used, so the smallest context will do.
            with llama_server(args.server, args.gguf, 512, args.out.with_suffix(".server.log")) as url:
                build_fixture(spec, corpus, args.gguf, args.model, thinking, args.n_ctx,
                              args.condition, tokenizer(url), args.out)
        elif args.api:
            run_api(spec, args.fixture, args.api, args.hardware, args.out)
        else:
            header, _ = load_fixture(spec, args.fixture)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with llama_server(args.server, args.gguf, header["n_ctx"],
                              args.out.with_suffix(".server.log")) as url:
                run_host(spec, args.fixture, args.gguf, url, args.hardware, args.out, args.cold,
                         SERVER_ARGS)
    except (EvalError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
