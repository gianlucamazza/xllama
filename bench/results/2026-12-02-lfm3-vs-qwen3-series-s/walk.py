#!/usr/bin/env python3
"""Recursive LocalState listing over deploy.sh: path<TAB>size per file."""
import json, subprocess, sys
deploy, pfn = sys.argv[1], sys.argv[2]
def ls(sub):
    out = subprocess.run([deploy, "list-localstate", pfn, sub], capture_output=True, text=True, check=True).stdout
    return json.loads(out).get("Items") or []
def walk(sub):
    for i in ls(sub):
        rel = (sub + "\\" if sub else "") + i["Name"]
        if i.get("Type") == 16:
            yield from walk(rel)
        else:
            yield rel, i.get("FileSize", 0)
for rel, size in walk(""):
    print(f"{rel}\t{size}")
