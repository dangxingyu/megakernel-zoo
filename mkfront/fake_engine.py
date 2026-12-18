#!/usr/bin/env python3
"""A stand-in for `serve_engine.py engine` (CPU only, standard library): the same Unix-socket protocol, a cohort
of up to --max-batch requests decoded together, one token per request every --step-ms. A request's tokens are its
own prompt ids, cycled, so that the text is real text of the model's vocabulary. For checking a front end, and for
measuring how many tokens per second a front end can stream when the engine is never the bottleneck."""
import argparse, json, os, queue, socket, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--sock", required=True)
ap.add_argument("--max-batch", type=int, default=8)
ap.add_argument("--step-ms", type=float, default=7.0)
a = ap.parse_args()
if os.path.exists(a.sock):
    os.unlink(a.sock)
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); srv.bind(a.sock); srv.listen(1)
print(f"fake engine ready sock={a.sock} step_ms={a.step_ms}", flush=True)
conn, _ = srv.accept()
inbox = queue.Queue()
def reader():
    with conn.makefile("r") as f:
        for line in f:
            inbox.put(json.loads(line))
    inbox.put(None)
threading.Thread(target=reader, daemon=True).start()
active = []  # [rid, ids, n, k]
nxt = time.perf_counter()
while True:
    while True:
        try:
            r = inbox.get_nowait() if active else inbox.get(timeout=0.5)
        except queue.Empty:
            break
        if r is None:
            raise SystemExit(0)
        if len(active) < a.max_batch:
            active.append([r["rid"], r["ids"], r["n"], 0])
        else:
            inbox.queue.appendleft(r); break
    if not active:
        nxt = time.perf_counter(); continue
    if a.step_ms > 0:
        nxt += a.step_ms / 1e3
        d = nxt - time.perf_counter()
        if d > 0: time.sleep(d)
    ev = []
    for r in active:
        rid, ids, n, k = r
        ev.append([rid, [ids[k % len(ids)]], k == n - 1]); r[3] += 1
    conn.sendall((json.dumps(ev, separators=(",", ":")) + "\n").encode())
    active = [r for r in active if r[3] < r[2]]
