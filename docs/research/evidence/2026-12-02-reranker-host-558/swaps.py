import json, sys
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
for q, r in a.items():
    if q.startswith("_"): continue
    x, y = r["logits"], b[q]["scores"]
    for i in range(len(x)):
        for j in range(i+1, len(x)):
            if (x[i]-x[j])*(y[i]-y[j]) < 0:
                print(q, f"docs {i},{j}", "ref", round(x[i],3), round(x[j],3), "gguf", round(y[i],3), round(y[j],3), "ref gap", round(abs(x[i]-x[j]),3))
