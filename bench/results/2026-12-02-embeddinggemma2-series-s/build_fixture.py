#!/usr/bin/env python3
"""Build fixture.json for the EmbeddingGemma 2 Series S slot from the host.

Host reference = the pinned llama-server (llama.cpp v0.8.0, 8642541b) through
scripts/eval-embedding-retrieval.py's Server, with the same flags as the
2026-12-02 retrieval receipts. Writes, next to this file:
  fixture.json  parity texts + host vectors, throughput texts + host token
                counts, Belebele-ita subset (queries, all 488 passages, host top-10)

Usage: <python> build_fixture.py <xllama checkout> <llama-server> <gguf>
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT, SERVER, GGUF = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SUBSET = 50  # first 50 Belebele-ita questions (q0..q49)

spec_mod = importlib.util.spec_from_file_location(
    "ev", ROOT / "scripts/eval-embedding-retrieval.py")
ev = importlib.util.module_from_spec(spec_mod)
sys.path.insert(0, str(ROOT / "scripts"))
spec_mod.loader.exec_module(ev)
spec = ev.load_spec()
prof = spec["profiles"]["embeddinggemma-2"]
q = lambda t: ev.format_query(prof, t)  # noqa: E731
d = lambda title, t: ev.format_document(prof, title, t)  # noqa: E731

PARITY = [
    q("What causes the northern lights?"),
    q("how do I reset a game controller"),
    q("Quanto dista Roma da Milano in treno?"),
    d("Aurora", "The northern lights are caused by charged particles from the sun "
      "colliding with gases in the upper atmosphere."),
    d("", "A controller can be reset by holding the pairing button for five seconds "
      "until the light blinks."),
    d("Treni", "Il treno ad alta velocità collega Roma e Milano in circa tre ore."),
    d("main.py", "def add(a, b):\n    return a + b\n"),
    "task: sentence similarity | query: The cat sat on the mat.",
    "task: classification | query: This product broke after two days, very disappointed.",
    d("Long", " ".join(["The console keeps one resident model and swaps it when a request "
                        "names another one."] * 14)),
]


def tokens(server, text):
    return len(ev.http_json(server.base + "/tokenize",
                            {"content": text, "add_special": True, "parse_special": True})["tokens"])


def sized_text(server, target):
    base = "The console runs a single resident model and swaps it when a request names another one. "
    reps = 1
    while tokens(server, d("", base * (reps + 1))) <= target:
        reps += 1
    text = d("", base * reps)
    return text, tokens(server, text)


def main():
    server = ev.Server(SERVER, GGUF, spec["server_args"], 4, 15, HERE / "host-server.log")
    try:
        parity = []
        for text in PARITY:
            vec, n, cut = server.embed(text, spec["max_input_tokens"])
            assert not cut, text
            parity.append({"input": text, "tokens": n, "vector": vec})
        tp = {}
        for target in (128, 500):
            text, n = sized_text(server, target)
            tp[str(target)] = {"input": text, "tokens": n}
    finally:
        server.stop()
    corpus, queries, _ = ev.belebele_task(
        ev.read_jsonl(ev.dataset_path(spec, "belebele-ita", ev.DEFAULT_CACHE)))
    runs = {}
    receipts = ROOT / "bench/results/2026-12-02-embedding-retrieval/embeddinggemma-2.runs.jsonl"
    for line in receipts.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["task"] == "belebele-ita":
            runs[r["qid"]] = r
    qids = [f"q{i}" for i in range(SUBSET)]
    fixture = {
        "model_gguf_sha256": spec["models"]["embeddinggemma-2"]["sha256"],
        "host": "llama-server v0.8.0 8642541b, " + " ".join(spec["server_args"]) + ", -t 4",
        "parity": parity,
        "throughput": tp,
        "belebele": {
            "dataset_sha256": spec["datasets"]["belebele-ita"]["sha256"],
            "passages": [{"id": pid, "input": d("", p["text"])} for pid, p in corpus.items()],
            "queries": [{"id": qid, "input": q(queries[qid]), "host_top10": runs[qid]["top"],
                         "host_ndcg10": runs[qid]["ndcg@10"]} for qid in qids],
        },
    }
    (HERE / "fixture.json").write_text(json.dumps(fixture, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"parity": [p["tokens"] for p in parity],
                      "throughput": {k: v["tokens"] for k, v in tp.items()},
                      "passages": len(corpus), "queries": len(qids)}))


main()
