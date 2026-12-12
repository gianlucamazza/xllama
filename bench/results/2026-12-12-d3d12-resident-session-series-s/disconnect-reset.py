# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
import http.client
import json
import socket
import struct
import sys
import time
import uuid

host, port, model, route = sys.argv[1:]
filler = ("Entry %s: the harbour master logged tide tables, cargo manifests and the crane "
          "maintenance schedule for pier seven. ")
prompt = "".join(filler % i for i in range(70))
body = {"model": model, "stream": True, "max_tokens": 16,
        "messages": [{"role": "user", "content": uuid.uuid4().hex + " " + prompt +
                      "Summarise the log."}]}
if route == "tool":
    body["tools"] = [{"type": "function", "function": {
        "name": "file_report", "description": "File a summary of the harbour log",
        "parameters": {"type": "object", "properties": {"summary": {"type": "string"}},
                       "required": ["summary"]}}}]
headers = {"Content-Type": "application/json"}
conn = http.client.HTTPConnection(host, int(port), timeout=15)
conn.connect()
conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
started = time.monotonic()
conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
response = conn.getresponse()
assert response.status == 200, response.status
line = response.readline()
assert line.startswith(b"data: "), line
opening = json.loads(line[6:])
assert opening["choices"][0]["delta"]["role"] == "assistant", opening
assert time.monotonic() - started < 3, "initial event was too late for the prefill probe"
time.sleep(3 - (time.monotonic() - started))
response.close()
conn.close()

started = time.monotonic()
probe = {"model": model, "max_tokens": 1,
         "messages": [{"role": "user", "content": "Say OK."}]}
c = http.client.HTTPConnection(host, int(port), timeout=30)
try:
    c.request("POST", "/v1/chat/completions", json.dumps(probe), headers)
    response = c.getresponse()
    assert response.status == 200, response.status
    assert json.loads(response.read())["usage"]["completion_tokens"] == 1
finally:
    c.close()
print(json.dumps({"route": route, "recovery_ms": round(1000 * (time.monotonic() - started))}))
