import json, sys, time, resource, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
torch.set_num_threads(4)
mdir, fix, out = sys.argv[1], sys.argv[2], sys.argv[3]
tok = AutoTokenizer.from_pretrained(mdir)
model = AutoModelForSequenceClassification.from_pretrained(mdir, torch_dtype=torch.float32).eval()
d = json.load(open(fix))
res = {}
t0 = time.time()
for q in d["queries"]:
    pairs = [[q["query"], doc] for doc in q["documents"]]
    with torch.no_grad():
        enc = tok(pairs, padding=True, truncation=True, max_length=512, return_tensors="pt")
        logits = model(**enc).logits.view(-1).float().tolist()
    res[q["id"]] = {"logits": logits, "n_tokens": enc["attention_mask"].sum(1).tolist()}
res["_meta"] = {"wall_s": time.time() - t0, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                "torch": torch.__version__, "dtype": "float32", "threads": 4,
                "first_pair_ids": tok(d["queries"][0]["query"], d["queries"][0]["documents"][0])["input_ids"]}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res["_meta"]))
