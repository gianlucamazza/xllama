#!/usr/bin/env python3
"""Host embedding retrieval eval over llama-server /v1/embeddings (#522).

Scores GGUF embedding models on the pinned retrieval tasks in
bench/eval/embedding-retrieval.json (BEIR SciFact on a seeded 600-document
corpus, Belebele Italian) with nDCG@10 and recall@10. Every model runs on the
same footing:

- the llama.cpp server binary the caller names, started by this script with the
  spec's server_args (no mmap, one slot, a 512-token physical batch);
- one input per request, as the app's Session::embed takes them;
- the query and document prefixes the model card documents (spec "profiles");
- inputs longer than max_input_tokens are tokenized with special tokens and cut
  to their first max_input_tokens tokens, the same rule as
  trim_tokens_for_pooling for MEAN and CLS pooling.

The GGUF is checked against the spec's sha256 before the server starts. Each
task writes one summary row to <out-dir>/<model>.jsonl and its per-query top-k
to <out-dir>/<model>.runs.jsonl, so the metrics can be recomputed without the
model. Throughput is corpus documents and tokens per second through HTTP, and
peak RSS is the server's VmHWM after the last task. Host figures, not Series S.

Scoring needs numpy (CI installs it for the comparator tests); fetching,
metrics and the comparison do not.

Usage:
  ./scripts/eval-embedding-retrieval.py --fetch
  ./scripts/eval-embedding-retrieval.py --model embed-nomic-v2-moe --gguf <file.gguf> \\
      --llama-server <path> --hardware <label> --out-dir bench/results/<date>-embedding-retrieval
  ./scripts/eval-embedding-retrieval.py --compare <out-dir> --baseline embed-nomic-v2-moe
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_datasets import (  # noqa: E402
    DEFAULT_CACHE,
    EvalError,
    dataset_path,
    fetch,
    sha256_file,
    validate_datasets,
)

SPEC_PATH = ROOT / "bench/eval/embedding-retrieval.json"
LAYOUTS = ("beir", "belebele")
BOOTSTRAP_SEED = 42
BOOTSTRAP_ROUNDS = 2000


# --- spec ----------------------------------------------------------------------


def load_spec(path: Path = SPEC_PATH) -> dict:
    spec = json.loads(path.read_text(encoding="utf-8"))
    validate_spec(spec)
    return spec


def validate_spec(spec: dict) -> None:
    datasets = spec.get("datasets") or {}
    validate_datasets(datasets)
    for key in ("max_input_tokens", "k"):
        if not isinstance(spec.get(key), int) or spec[key] <= 0:
            raise EvalError(f"spec {key} must be a positive int")
    tasks = spec.get("tasks") or {}
    if not tasks:
        raise EvalError("spec needs tasks")
    for name, task in tasks.items():
        layout = task.get("layout")
        if layout not in LAYOUTS:
            raise EvalError(f"task {name}: layout must be one of {LAYOUTS}")
        refs = ("corpus", "queries", "qrels") if layout == "beir" else ("source",)
        for ref in refs:
            if task.get(ref) not in datasets:
                raise EvalError(f"task {name}: unknown dataset {task.get(ref)!r} for {ref}")
        for key in ("n_queries", "n_docs"):
            if not isinstance(task.get(key), int) or task[key] <= 0:
                raise EvalError(f"task {name}: {key} must be a positive int")
        sample = task.get("corpus_sample")
        if sample is not None:
            if layout != "beir" or sample.get("size") != task["n_docs"]:
                raise EvalError(f"task {name}: corpus_sample needs a beir task and size == n_docs")
            if not isinstance(sample.get("seed"), int) or not re.fullmatch(
                r"[0-9a-f]{64}", str(sample.get("ids_sha256"))
            ):
                raise EvalError(f"task {name}: corpus_sample needs an int seed and ids_sha256")
    profiles = spec.get("profiles") or {}
    for name, prof in profiles.items():
        for key in ("query", "document", "source"):
            if not prof.get(key):
                raise EvalError(f"profile {name}: missing {key}")
        if "{text}" not in prof["query"] or "{text}" not in prof["document"]:
            raise EvalError(f"profile {name}: query and document need {{text}}")
    models = spec.get("models") or {}
    if not models:
        raise EvalError("spec needs models")
    for name, model in models.items():
        if model.get("profile") not in profiles:
            raise EvalError(f"model {name}: unknown profile {model.get('profile')!r}")
        for key in ("file", "sha256", "repo"):
            if not model.get(key):
                raise EvalError(f"model {name}: missing {key}")


# --- inputs --------------------------------------------------------------------


def format_query(profile: dict, text: str) -> str:
    return profile["query"].replace("{text}", text.strip())


def format_document(profile: dict, title: str, text: str) -> str:
    """Fill a document template.

    {title_space} is the title and a space when there is one, else nothing (the
    BEIR title + text concatenation); {title_or_none} is the title or the word
    none (EmbeddingGemma's documented form without a title).
    """
    title = (title or "").strip()
    return (
        profile["document"]
        .replace("{title_space}", f"{title} " if title else "")
        .replace("{title_or_none}", title or "none")
        .replace("{text}", (text or "").strip())
    )


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def parse_qrels(lines: list[str]) -> dict[str, dict[str, int]]:
    """BEIR qrels TSV (header query-id, corpus-id, score) to {qid: {docid: rel}}."""
    qrels: dict[str, dict[str, int]] = {}
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        cols = line.rstrip("\n").split("\t")
        if i == 0 and cols[0] == "query-id":
            continue
        if len(cols) != 3:
            raise EvalError(f"qrels line {i + 1}: expected 3 columns")
        qrels.setdefault(cols[0], {})[cols[1]] = int(cols[2])
    return qrels


def belebele_task(rows: list[dict]) -> tuple[dict, dict, dict]:
    """Belebele as retrieval, as MTEB's BelebeleRetrieval frames it: each question
    is a query and its FLORES passage is the one relevant document. Passages are
    deduplicated by text and numbered in order of first appearance."""
    corpus: dict[str, dict] = {}
    by_text: dict[str, str] = {}
    queries: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = {}
    for i, row in enumerate(rows):
        passage = row["flores_passage"]
        if passage not in by_text:
            by_text[passage] = f"p{len(by_text)}"
            corpus[by_text[passage]] = {"title": "", "text": passage}
        qid = f"q{i}"
        queries[qid] = row["question"]
        qrels[qid] = {by_text[passage]: 1}
    return corpus, queries, qrels


def ids_sha256(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def sample_corpus(corpus: dict, qrels: dict, size: int, seed: int) -> dict:
    """Every document judged relevant to a kept query, then a seeded sample of the
    other documents up to |size|, in the corpus's own order."""
    relevant = {d for rel in qrels.values() for d, r in rel.items() if r > 0 and d in corpus}
    if len(relevant) > size:
        raise EvalError(f"corpus sample of {size} is smaller than the {len(relevant)} relevant docs")
    others = sorted(d for d in corpus if d not in relevant)
    keep = relevant | set(random.Random(seed).sample(others, size - len(relevant)))
    return {d: v for d, v in corpus.items() if d in keep}


def load_task(spec: dict, name: str, cache: Path) -> tuple[dict, dict, dict]:
    """Return corpus {docid: {title, text}}, queries {qid: text}, qrels {qid: {docid: rel}}.
    Only queries with at least one relevant document are kept, as BEIR does."""
    task = spec["tasks"][name]
    if task["layout"] == "belebele":
        corpus, queries, qrels = belebele_task(read_jsonl(dataset_path(spec, task["source"], cache)))
    else:
        corpus = {
            str(r["_id"]): {"title": r.get("title") or "", "text": r.get("text") or ""}
            for r in read_jsonl(dataset_path(spec, task["corpus"], cache))
        }
        all_queries = {
            str(r["_id"]): r["text"] for r in read_jsonl(dataset_path(spec, task["queries"], cache))
        }
        path = dataset_path(spec, task["qrels"], cache)
        qrels = parse_qrels(path.read_text(encoding="utf-8").splitlines())
        queries = {q: all_queries[q] for q in qrels if q in all_queries}
    qrels = {q: rel for q, rel in qrels.items() if q in queries and any(v > 0 for v in rel.values())}
    queries = {q: queries[q] for q in qrels}
    sample = task.get("corpus_sample")
    if sample:
        corpus = sample_corpus(corpus, qrels, sample["size"], sample["seed"])
        got = ids_sha256(corpus)
        if got != sample["ids_sha256"]:
            raise EvalError(f"task {name}: sampled ids sha256 {got} != pinned {sample['ids_sha256']}")
    if len(queries) != task["n_queries"] or len(corpus) != task["n_docs"]:
        raise EvalError(
            f"task {name}: {len(queries)} queries / {len(corpus)} docs, spec pins "
            f"{task['n_queries']} / {task['n_docs']}"
        )
    return corpus, queries, qrels


# --- metrics -------------------------------------------------------------------


def ndcg_at_k(ranked: list[str], rels: dict[str, int], k: int) -> float:
    """nDCG@k with linear gain and log2(rank + 1) discount (trec_eval, BEIR)."""
    dcg = sum(rels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted((r for r in rels.values() if r > 0), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: list[str], rels: dict[str, int], k: int) -> float:
    relevant = {d for d, r in rels.items() if r > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def paired_bootstrap(a: list[float], b: list[float], rounds: int = BOOTSTRAP_ROUNDS,
                     seed: int = BOOTSTRAP_SEED) -> dict:
    """Mean of a - b over paired queries and its 95% percentile bootstrap interval."""
    if len(a) != len(b) or not a:
        raise EvalError("paired bootstrap needs two equal, non-empty lists")
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(rounds))
    return {
        "delta": mean(diffs),
        "ci_low": means[int(0.025 * rounds)],
        "ci_high": means[int(0.975 * rounds) - 1],
        "n": n,
    }


# --- server --------------------------------------------------------------------


def http_json(url: str, body: dict | None = None, timeout: float = 600.0) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raise EvalError(f"HTTP {e.code}: {e.read()[:300]!r}") from e


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def vm_hwm_mib(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


class Server:
    def __init__(self, binary: Path, gguf: Path, server_args: list[str], threads: int, nice: int,
                 log: Path):
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        cmd = ["nice", "-n", str(nice), str(binary), "-m", str(gguf), "-t", str(threads),
               "--host", "127.0.0.1", "--port", str(self.port), *server_args]
        self.cmd = cmd
        self.log = log.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise EvalError(f"llama-server exited with {self.proc.returncode}; see {log}")
            try:
                if http_json(self.base + "/health", timeout=5).get("status") == "ok":
                    return
            except (EvalError, OSError):
                pass
            time.sleep(1)
        self.stop()
        raise EvalError("llama-server did not become healthy in 300 s")

    def embed(self, text: str, max_tokens: int) -> tuple[list[float], int, bool]:
        """Embed one input; returns the vector, its token count and whether it was cut."""
        try:
            resp = http_json(self.base + "/v1/embeddings", {"input": text})
            truncated = False
        except EvalError as e:
            if "too large" not in str(e) and "larger than" not in str(e):
                raise
            tokens = http_json(
                self.base + "/tokenize",
                {"content": text, "add_special": True, "parse_special": True},
            )["tokens"]
            if len(tokens) <= max_tokens:
                raise
            resp = http_json(self.base + "/v1/embeddings", {"input": tokens[:max_tokens]})
            truncated = True
        vec = resp["data"][0]["embedding"]
        return vec, int(resp.get("usage", {}).get("prompt_tokens", 0)), truncated

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()


def server_version(binary: Path) -> str:
    out = subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=60)
    lines = [ln for ln in (out.stdout + out.stderr).splitlines() if ln.startswith("version:")]
    return lines[0] if lines else "unknown"


# --- run -----------------------------------------------------------------------


def top_k(query_vecs: list[list[float]], doc_vecs: list[list[float]], k: int) -> list[list[int]]:
    import numpy as np  # only the scoring step needs it

    d = np.asarray(doc_vecs, dtype=np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    q = np.asarray(query_vecs, dtype=np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    scores = q @ d.T
    out = []
    for row in scores:
        # Stable order: descending score, then document index.
        idx = np.argsort(-row, kind="stable")[:k]
        out.append([int(i) for i in idx])
    return out


def run_task(args, spec: dict, server: Server, name: str, out, runs) -> dict:
    corpus, queries, qrels = load_task(spec, name, args.cache)
    profile = spec["profiles"][spec["models"][args.model]["profile"]]
    max_tokens = spec["max_input_tokens"]
    k = spec["k"]
    doc_ids = list(corpus)
    qids = list(queries)
    if args.limit:
        qids = qids[: args.limit]

    load_start = os.getloadavg()[0]
    doc_vecs, doc_tokens, doc_cut = [], 0, 0
    start = time.monotonic()
    for i, did in enumerate(doc_ids, 1):
        vec, n_tok, cut = server.embed(
            format_document(profile, corpus[did]["title"], corpus[did]["text"]), max_tokens
        )
        doc_vecs.append(vec)
        doc_tokens += n_tok
        doc_cut += cut
        if args.verbose and i % 500 == 0:
            print(f"{name} docs {i}/{len(doc_ids)}", file=sys.stderr)
    doc_s = time.monotonic() - start

    query_vecs, q_cut = [], 0
    start = time.monotonic()
    for qid in qids:
        vec, _, cut = server.embed(format_query(profile, queries[qid]), max_tokens)
        query_vecs.append(vec)
        q_cut += cut
    query_s = time.monotonic() - start

    ranked = top_k(query_vecs, doc_vecs, k)
    ndcg, recall = [], []
    for qid, idx in zip(qids, ranked):
        ids = [doc_ids[i] for i in idx]
        n = ndcg_at_k(ids, qrels[qid], k)
        r = recall_at_k(ids, qrels[qid], k)
        ndcg.append(n)
        recall.append(r)
        runs.write(json.dumps({"task": name, "qid": qid, "top": ids, f"ndcg@{k}": round(n, 6),
                               f"recall@{k}": round(r, 6)}) + "\n")

    task = spec["tasks"][name]
    refs = [task[r] for r in ("corpus", "queries", "qrels", "source") if r in task]
    summary = {
        "type": "summary",
        "schema": 1,
        "date": dt.date.today().isoformat(),
        "hardware": args.hardware,
        "model": args.model,
        "gguf": spec["models"][args.model]["file"],
        "gguf_sha256": spec["models"][args.model]["sha256"],
        "profile": spec["models"][args.model]["profile"],
        "server": server_version(args.llama_server),
        "threads": args.threads,
        "task": name,
        "dataset_sha256": {r: spec["datasets"][r]["sha256"] for r in refs},
        "spec_sha256": sha256_file(args.spec),
        "partial": bool(args.limit and args.limit < task["n_queries"]),
        "n_queries": len(qids),
        "n_docs": len(doc_ids),
        "dims": len(doc_vecs[0]),
        f"ndcg@{k}": round(mean(ndcg), 4),
        f"recall@{k}": round(mean(recall), 4),
        "docs_truncated": doc_cut,
        "queries_truncated": q_cut,
        "doc_tokens": doc_tokens,
        "doc_seconds": round(doc_s, 2),
        "docs_per_s": round(len(doc_ids) / doc_s, 2),
        "doc_tokens_per_s": round(doc_tokens / doc_s, 1),
        "query_seconds": round(query_s, 2),
        # Host 1-minute load average at the start and end of the task: throughput
        # on a shared host is only comparable at similar load.
        "loadavg_1m": [round(load_start, 2), round(os.getloadavg()[0], 2)],
    }
    out.write(json.dumps(summary) + "\n")
    out.flush()
    return summary


def recorded_command(cmd: list[str]) -> list[str]:
    """The server command with local paths cut to their file names."""
    return [os.path.basename(c) if os.sep in c else c for c in cmd]


def run_model(args, spec: dict) -> int:
    model = spec["models"][args.model]
    got = sha256_file(args.gguf)
    if got != model["sha256"]:
        raise EvalError(f"{args.gguf}: sha256 {got} != pinned {model['sha256']}")
    names = args.tasks.split(",") if args.tasks else list(spec["tasks"])
    unknown = [n for n in names if n not in spec["tasks"]]
    if unknown:
        raise EvalError(f"unknown task(s): {', '.join(unknown)}")
    for name in names:  # fail before the server starts if a dataset is missing
        load_task(spec, name, args.cache)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log = args.server_log or (args.cache / f"{args.model}.server.log")
    server = Server(args.llama_server, args.gguf, spec["server_args"], args.threads, args.nice, log)
    summaries = []
    try:
        with (args.out_dir / f"{args.model}.jsonl").open("a", encoding="utf-8") as out, \
                (args.out_dir / f"{args.model}.runs.jsonl").open("a", encoding="utf-8") as runs:
            for name in names:
                s = run_task(args, spec, server, name, out, runs)
                summaries.append(s)
                k = spec["k"]
                print(f"{args.model:20s} {name:13s} nDCG@{k} {s[f'ndcg@{k}']:.4f}  "
                      f"recall@{k} {s[f'recall@{k}']:.4f}  {s['docs_per_s']:.1f} docs/s  "
                      f"({s['docs_truncated']} docs cut)")
            peak = vm_hwm_mib(server.proc.pid)
            out.write(json.dumps({"type": "process", "model": args.model,
                                  "peak_rss_mib": round(peak, 1) if peak else None,
                                  "command": recorded_command(server.cmd)}) + "\n")
            print(f"{args.model:20s} peak RSS {peak:.0f} MiB" if peak else "peak RSS unavailable")
    finally:
        server.stop()
    return 0


# --- compare -------------------------------------------------------------------


def load_runs(path: Path, k: int) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for row in read_jsonl(path):
        out.setdefault(row["task"], {})[row["qid"]] = row[f"ndcg@{k}"]
    return out


def compare(out_dir: Path, baseline: str, k: int) -> list[dict]:
    """Paired per-query nDCG@k differences of every model against the baseline,
    per task and pooled over every query of every task (task "all")."""
    base = load_runs(out_dir / f"{baseline}.runs.jsonl", k)
    rows = []
    for path in sorted(out_dir.glob("*.runs.jsonl")):
        name = path.name[: -len(".runs.jsonl")]
        if name == baseline:
            continue
        other = load_runs(path, k)
        pooled_a: list[float] = []
        pooled_b: list[float] = []
        for task, scores in sorted(base.items()):
            if task not in other or set(other[task]) != set(scores):
                raise EvalError(f"{name}: task {task} does not cover the baseline's queries")
            qids = sorted(scores)
            a = [other[task][q] for q in qids]
            b = [scores[q] for q in qids]
            pooled_a += a
            pooled_b += b
            rows.append({"model": name, "baseline": baseline, "task": task,
                         **paired_bootstrap(a, b)})
        rows.append({"model": name, "baseline": baseline, "task": "all",
                     **paired_bootstrap(pooled_a, pooled_b)})
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fetch", action="store_true", help="download and verify the pinned datasets")
    ap.add_argument("--model", help="model key in the spec")
    ap.add_argument("--gguf", type=Path, help="GGUF file; must match the spec's sha256")
    ap.add_argument("--llama-server", type=Path, help="llama-server binary at the repo's pin")
    ap.add_argument("--hardware", help="explicit hardware label (required to run)")
    ap.add_argument("--out-dir", type=Path, help="results directory; files are appended")
    ap.add_argument("--server-log", type=Path, help="server log path (default: in --cache)")
    ap.add_argument("--tasks", help="comma-separated task ids (default: every task)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--nice", type=int, default=15)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--spec", type=Path, default=SPEC_PATH)
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke only: first N queries per task; the summary is marked partial")
    ap.add_argument("--compare", type=Path, metavar="OUT_DIR",
                    help="print paired nDCG differences against --baseline")
    ap.add_argument("--baseline", default="embed-nomic-v2-moe")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    # SIGTERM runs the finally blocks, so the server this script started stops too.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    try:
        spec = load_spec(args.spec)
        if args.fetch:
            fetch(spec, args.cache)
            if not args.model:
                return 0
        if args.compare:
            for row in compare(args.compare, args.baseline, spec["k"]):
                print(json.dumps({key: round(v, 4) if isinstance(v, float) else v
                                  for key, v in row.items()}))
            return 0
        if not (args.model and args.gguf and args.llama_server and args.hardware and args.out_dir):
            ap.error("--model, --gguf, --llama-server, --hardware and --out-dir are required")
        if args.model not in spec["models"]:
            raise EvalError(f"unknown model {args.model!r}")
        return run_model(args, spec)
    except EvalError as e:
        print(f"eval-embedding-retrieval: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
