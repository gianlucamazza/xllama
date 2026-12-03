import json, sys, time, urllib.request, statistics
port, fix, out, pid = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
import os
def cpu_s():
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
url = f"http://127.0.0.1:{port}/v1/rerank"
def post(body):
    r = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    c = cpu_s(); t = time.perf_counter(); d = json.load(urllib.request.urlopen(r, timeout=600)); dt = time.perf_counter() - t
    CPU.append(cpu_s() - c); return d, dt
CPU = []
d = json.load(open(fix)); res = {}
for q in d["queries"]:
    lat = []
    for _ in range(int(os.environ.get("REPS", "3"))):
        r, dt = post({"query": q["query"], "documents": q["documents"], "top_n": len(q["documents"])}); lat.append(dt)
    scores = [None] * len(q["documents"])
    for x in r["results"]: scores[x["index"]] = x["relevance_score"]
    res[q["id"]] = {"scores": scores, "lat_s": lat, "cpu_s": CPU[-len(lat):], "usage": r.get("usage")}
json.dump(res, open(out, "w"), indent=1)
tk = lambda t: len(json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/tokenize", data=json.dumps({"content": t}).encode(), headers={"Content-Type": "application/json"})))["tokens"])
if os.environ.get("SKIP_TP"): sys.exit(0)
# throughput at fixed pair lengths: 8 docs per request, doc built to target tokens per pair
base = "The console runs a single resident model and swaps it when a request names another one. "
tp = {}
per = tk(base); qn = tk("how does the console swap models?")
for target in (128, 256, 500):
    reps = max(1, (target - qn - 4) // per)
    doc = (base * reps)
    docs = [doc] * 8
    post({"query": "how does the console swap models?", "documents": docs})  # warm
    lat = []
    for _ in range(3):
        r, dt = post({"query": "how does the console swap models?", "documents": docs}); lat.append(dt)
    tp[target] = {"pairs_per_req": 8, "pair_tokens_est": qn + 4 + reps * per, "tokens_total": (r.get("usage") or {}).get("total_tokens") or (r.get("usage") or {}).get("prompt_tokens"), "median_s": statistics.median(lat), "median_cpu_s": statistics.median(CPU[-3:]), "loadavg": open("/proc/loadavg").read().split()[:3], "pairs_per_s": 8 / statistics.median(lat)}
res["_throughput"] = tp
json.dump(res, open(out, "w"), indent=1); print(json.dumps(tp))
