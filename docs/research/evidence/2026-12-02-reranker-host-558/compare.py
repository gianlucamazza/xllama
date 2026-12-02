import json, sys, math
ref = json.load(open(sys.argv[1])); srv = json.load(open(sys.argv[2]))
def ranks(v):
    o = sorted(range(len(v)), key=lambda i: -v[i]); r = [0]*len(v)
    for k, i in enumerate(o): r[i] = k
    return r
def pearson(a, b):
    ma, mb = sum(a)/len(a), sum(b)/len(b)
    num = sum((x-ma)*(y-mb) for x, y in zip(a, b))
    return num / math.sqrt(sum((x-ma)**2 for x in a) * sum((y-mb)**2 for y in b))
def spearman(a, b): return pearson(ranks(a), ranks(b))
def kendall(a, b):
    n=len(a); c=d=0
    for i in range(n):
        for j in range(i+1,n):
            s=(a[i]-a[j])*(b[i]-b[j]); c+= s>0; d+= s<0
    return (c-d)/(n*(n-1)/2)
sig = lambda x: 1/(1+math.exp(-x))
allr, alls, rows = [], [], []
for qid, r in ref.items():
    if qid.startswith("_"): continue
    a = r["logits"]; b = srv[qid]["scores"]
    allr += a; alls += b
    top1 = max(range(len(a)), key=lambda i: a[i]) == max(range(len(b)), key=lambda i: b[i])
    same = sorted(range(len(a)), key=lambda i: -a[i]) == sorted(range(len(b)), key=lambda i: -b[i])
    mad = max(abs(x-y) for x, y in zip(a, b)); madp = max(abs(sig(x)-sig(y)) for x, y in zip(a, b))
    rows.append((qid, top1, same, round(spearman(a,b),4), round(kendall(a,b),4), round(mad,4), round(madp,4)))
    print(qid, "top1", top1, "order", same, "spearman", rows[-1][3], "kendall", rows[-1][4], "max|dlogit|", rows[-1][5], "max|dsigmoid|", rows[-1][6])
print("ALL pearson", round(pearson(allr, alls),5), "spearman", round(spearman(allr, alls),5), "n", len(allr),
      "max|dlogit|", round(max(abs(x-y) for x,y in zip(allr,alls)),4), "mean|dlogit|", round(sum(abs(x-y) for x,y in zip(allr,alls))/len(allr),4))
