#!/usr/bin/env python3
"""mk: the agent's tool in a local autoresearch run (agents and GPU on the same machine).

    mk submit --title T --hypothesis H [--category C] [--quick]   evaluate engine/ as it is now; the only thing that counts
    mk board                                                     every submission, the best so far, reference lines, time left
    mk note "text"                                               a line on the run's timeline

`mk submit` copies the workspace's engine/ to a sealed directory, runs the run's evaluator on the copy and appends the
result to RUN/ledger.jsonl; the source and the full result are kept under RUN/submissions/<sid>/. The run directory is
$MK_RUN (the wrapper RUN/bin/mk sets it). A track-C run (run.json "track": "C") runs the evaluator with MK_TRACK=c and
--track c; run.json's "model_dir" / "ref_dir" become MK_MODEL_DIR / MK_REF_DIR when the environment has none (a Mac run
from autoresearch/start.py --card m5max); run.json's "eval_args" are appended to the evaluator's command line.

A swarm run (autoresearch/launch_swarm.sh: several agents, one board, one GPU) sets MK_AGENT (the agent's name) and
MK_WORKSPACE (its own workspace) in each agent's wrapper and adds:

    mk gpu [--max-min 20] -- CMD ...   run CMD on the GPU, alone. Agents see no GPU otherwise (CUDA_VISIBLE_DEVICES is
                                       empty); every GPU use and every evaluation waits in one queue (RUN/gpu.lock)
    mk post "text" [--to NAME]         a message to the team, or to one agent
    mk inbox [--all]                   what is new since you last looked: messages, results, notes, memory, claims
    mk claim "what you will try"       tell the team you are on it; mk claims lists the open ones, mk release ID closes one
    mk remember "fact"                 shared memory: a measured fact or lesson every agent should know; mk memory lists it
    mk who                             the team, who holds the GPU and who waits for it

Every command of an agent in a swarm ends with one line when something is new for it (run `mk inbox`).
Standard library only.
"""
import argparse
import contextlib
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

RUN = Path(os.environ.get("MK_RUN") or ".").resolve()
ZOO = Path(__file__).resolve().parents[1]
AGENT = os.environ.get("MK_AGENT", "")
SHARED = RUN / "shared"
FEEDS = {"messages": SHARED / "messages.jsonl", "results": RUN / "ledger.jsonl", "notes": RUN / "notes.jsonl",
         "memory": SHARED / "memory.jsonl", "claims": SHARED / "claims.jsonl"}


def cfg() -> dict:
    return json.loads((RUN / "run.json").read_text())


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(row) + "\n")


def rows() -> list[dict]:
    return sorted(read_jsonl(RUN / "ledger.jsonl"), key=lambda r: r["sid"])


def hours_used(c: dict) -> float:
    return (time.time() - c["started_at"]) / 3600


def workspace() -> Path:
    return Path(os.environ["MK_WORKSPACE"]).resolve() if os.environ.get("MK_WORKSPACE") else RUN / "workspace"


def gpu_env() -> dict:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = os.environ.get("MK_GPU_DEVICES", "0")
    return env


@contextlib.contextmanager
def gpu_lock(label: str):
    """Hold the run's GPU alone. Waiters are listed in RUN/shared/gpu_wait/, the holder in RUN/shared/gpu_holder.json."""
    if not AGENT:  # a run with one agent: nothing to share
        yield
        return
    (SHARED / "gpu_wait").mkdir(parents=True, exist_ok=True)
    me = SHARED / "gpu_wait" / f"{AGENT}-{os.getpid()}.json"
    me.write_text(json.dumps({"agent": AGENT, "what": label[:200], "since": time.time()}))
    t0 = time.time()
    holder_file = SHARED / "gpu_holder.json"
    with open(RUN / "gpu.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                h = json.loads(holder_file.read_text())
                print(f"[mk] GPU busy: {h['agent']} since {(time.time() - h['since']) / 60:.1f} min ({h['what'][:80]}); waiting", flush=True)
            except (OSError, ValueError, KeyError):
                print("[mk] GPU busy; waiting", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        me.unlink(missing_ok=True)
        waited = time.time() - t0
        if waited > 5:
            print(f"[mk] got the GPU after {waited / 60:.1f} min", flush=True)
        holder_file.write_text(json.dumps({"agent": AGENT, "what": label[:200], "since": time.time(), "waited_s": round(waited), "pid": os.getpid()}))
        append_jsonl(SHARED / "gpu_log.jsonl", {"agent": AGENT, "what": label[:200], "start": time.time(), "waited_s": round(waited)})
        try:
            yield
        finally:
            holder_file.unlink(missing_ok=True)
            me.unlink(missing_ok=True)


def alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (ProcessLookupError, ValueError, TypeError):
        return False
    except PermissionError:
        return True


def git_head(ws: Path) -> str | None:
    try:
        head = subprocess.run(["git", "-C", str(ws), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=20).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ws), "status", "--porcelain", "--", "engine"], capture_output=True, text=True, timeout=20).stdout.strip()
        return (head + ("+dirty" if dirty else "")) if head else None
    except (OSError, subprocess.SubprocessError):
        return None


def new_sid() -> tuple[str, Path]:
    (RUN / "submissions").mkdir(exist_ok=True)
    n = len(list((RUN / "submissions").iterdir())) + 1
    while True:
        sid = f"s{n:04d}"
        try:
            (RUN / "submissions" / sid).mkdir()
            return sid, RUN / "submissions" / sid
        except FileExistsError:
            n += 1


def submit(args) -> int:
    c = cfg()
    if hours_used(c) >= c["hours"]:
        print(f"the run's {c['hours']:g} hours are used up; nothing more is evaluated")
        return 1
    ws = workspace()
    sid, sub = new_sid()
    sealed = sub / "sealed"
    shutil.copytree(ws / "engine", sealed / "engine", ignore=shutil.ignore_patterns("__pycache__", "*.so", "build"))  # sealed now, not when the GPU frees
    with tarfile.open(sub / "src.tgz", "w:gz") as tar:
        tar.add(sealed / "engine", arcname="engine")
    commit = git_head(ws)
    evaluator = ZOO / "eval" / ("online_eval.py" if c.get("eval") == "online" else "kernel_eval.py")
    cmd = [sys.executable, str(evaluator), "--workspace", str(sealed), "--out", str(sub / "result.json")] + (["--quick"] if args.quick else [])
    cmd += [str(a) for a in c.get("eval_args", [])]
    env = gpu_env() if AGENT else dict(os.environ)
    if str(c.get("track", "")).upper() == "C":  # track C: the evaluator's lossless rules (eval/kernel_eval.py --track c)
        env["MK_TRACK"] = "c"
        if c.get("eval") != "online":
            cmd += ["--track", "c"]
    for key, name in (("model_dir", "MK_MODEL_DIR"), ("ref_dir", "MK_REF_DIR")):  # run.json's paths when the environment has none
        if c.get(key) and not env.get(name):
            env[name] = c[key]
    print(f"{sid}: sealed{' (' + commit + ')' if commit else ''}; evaluating (this takes minutes; log in {sub / 'eval.log'})", flush=True)
    t0 = time.time()
    with gpu_lock(f"mk submit {sid} {args.title}"):
        t_gpu = time.time()
        with open(sub / "eval.log", "w") as log:
            try:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ZOO, env=env, timeout=c.get("eval_timeout_s", 5400)).returncode
            except subprocess.TimeoutExpired:
                rc = 124
    result = json.loads((sub / "result.json").read_text()) if (sub / "result.json").exists() else {"status": "error", "message": f"the evaluator exited with {rc}; see eval.log"}
    head = result.get("headline") or {}
    row = {"sid": sid, "ts": time.time(), "hours": round(hours_used(c), 3), "title": args.title, "hypothesis": args.hypothesis, "category": args.category,
           "quick": bool(args.quick), "status": result.get("status"), "metric": head.get("metric"), "value": head.get("value"),
           "lower_is_better": head.get("lower_is_better", True), "message": result.get("message"), "eval_seconds": round(time.time() - t_gpu, 1)}
    if AGENT:
        row.update(agent=AGENT, commit=commit, queued_seconds=round(t_gpu - t0, 1))
    append_jsonl(RUN / "ledger.jsonl", row)
    shutil.rmtree(sealed, ignore_errors=True)
    print(f"{sid}: {row['status']}" + (f", {row['metric']} = {row['value']:.4g}" if row["value"] is not None else "") + f"\n{row['message']}")
    gates = {k: v.get("pass") for k, v in (result.get("gates") or {}).items()}
    if gates:
        print("gates: " + ", ".join(f"{k} {'ok' if v else 'FAILED'}" for k, v in gates.items()))
    return 0


def gpu(args) -> int:
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        print("usage: mk gpu [--max-min 20] -- CMD ...")
        return 2
    limit = max(1.0, min(float(args.max_min), 30.0))
    with gpu_lock(" ".join(cmd)):
        try:
            proc = subprocess.Popen(cmd, env=gpu_env(), start_new_session=True)
        except OSError as e:
            print(f"[mk] cannot run {cmd[0]}: {e}")
            return 127
        try:
            rc = proc.wait(timeout=limit * 60)
        except subprocess.TimeoutExpired:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, sig)
                time.sleep(3)
            print(f"[mk] stopped after {limit:g} min (the GPU is shared: --max-min, at most 30)")
            rc = 124
    return rc


def board(_args) -> int:
    c, rs = cfg(), rows()
    left = c["hours"] - hours_used(c)
    print(f"{c['model']} on {c['card']}: {hours_used(c):.2f} of {c['hours']:g} hours used, {max(left, 0):.2f} left; {len(rs)} submissions")
    for ref in c.get("reference_lines", []):
        print(f"  reference  {ref['value']:>10.4g}  {ref['name']}" + (f"  ({ref['note']})" if ref.get("note") else ""))
    ranked = [r for r in rs if r["status"] == "valid" and r["value"] is not None and not r["quick"]]
    if ranked:
        best = (min if ranked[0]["lower_is_better"] else max)(ranked, key=lambda r: r["value"])
        print(f"  best       {best['value']:>10.4g}  {best['sid']}" + (f"  [{best['agent']}]" if best.get("agent") else "") + f"  {best['title']}")
    for r in rs:
        value = f"{r['value']:.4g}" if r["value"] is not None else "-"
        by = f"{r['agent']:>8s} " if r.get("agent") else ""
        print(f"  {r['sid']}  {r['hours']:6.2f} h  {by}{r['status'] or '?':9s} {value:>10s}  {'quick ' if r['quick'] else ''}{r['title']}")
    if c.get("swarm"):
        who(None)
    return 0


def note(args) -> int:
    row = {"ts": time.time(), "hours": round(hours_used(cfg()), 3), "text": args.text}
    if AGENT:
        row["agent"] = AGENT
    append_jsonl(RUN / "notes.jsonl", row)
    return 0


# ------------------------------------------------------------------------------------------------------ the swarm
def need_agent() -> None:
    if not AGENT:
        raise SystemExit("this command belongs to a swarm run (MK_AGENT is not set)")


def post(args) -> int:
    need_agent()
    append_jsonl(FEEDS["messages"], {"ts": time.time(), "hours": round(hours_used(cfg()), 3), "from": AGENT, "to": args.to or "all", "text": args.text})
    print("posted" + (f" to {args.to}" if args.to else " to the team"))
    return 0


def remember(args) -> int:
    need_agent()
    append_jsonl(FEEDS["memory"], {"ts": time.time(), "hours": round(hours_used(cfg()), 3), "from": AGENT, "text": args.text})
    print("remembered")
    return 0


def memory(_args) -> int:
    for m in read_jsonl(FEEDS["memory"]):
        print(f"[{m['hours']:5.2f} h {m['from']}] {m['text']}")
    return 0


def claim(args) -> int:
    need_agent()
    cid = f"c{len(read_jsonl(FEEDS['claims'])) + 1:03d}"
    append_jsonl(FEEDS["claims"], {"id": cid, "ts": time.time(), "hours": round(hours_used(cfg()), 3), "from": AGENT, "text": args.text, "status": "open"})
    print(f"{cid}: claimed. Close it with `mk release {cid} --result \"what came of it\"`")
    return 0


def open_claims() -> dict:
    state: dict = {}
    for row in read_jsonl(FEEDS["claims"]):
        if row.get("status") == "open":
            state[row["id"]] = row
        else:
            state.pop(row["id"], None)
    return state


def release(args) -> int:
    need_agent()
    append_jsonl(FEEDS["claims"], {"id": args.id, "ts": time.time(), "hours": round(hours_used(cfg()), 3), "from": AGENT, "status": "closed", "result": args.result or ""})
    print(f"{args.id}: closed")
    return 0


def claims(_args) -> int:
    for cid, row in open_claims().items():
        print(f"{cid}  [{row['hours']:5.2f} h {row['from']}] {row['text']}")
    return 0


def who(_args) -> int:
    c = cfg()
    team = ", ".join(f"{a['name']} ({a['model']})" for a in c.get("swarm", {}).get("agents", []))
    print(f"  team       {team}")
    try:
        h = json.loads((SHARED / "gpu_holder.json").read_text())
        if "pid" in h and not alive(h["pid"]):
            raise ValueError("stale")
        print(f"  gpu        {h['agent']} for {(time.time() - h['since']) / 60:.1f} min: {h['what'][:90]}")
    except (OSError, ValueError, KeyError):
        print("  gpu        free")
    for w in sorted((SHARED / "gpu_wait").glob("*.json")) if (SHARED / "gpu_wait").exists() else []:
        with contextlib.suppress(OSError, ValueError, KeyError):
            if not alive(w.stem.rsplit("-", 1)[1]):  # a waiter that was killed while it waited
                w.unlink(missing_ok=True)
                continue
            d = json.loads(w.read_text())
            print(f"  waiting    {d['agent']} for {(time.time() - d['since']) / 60:.1f} min: {d['what'][:90]}")
    oc = open_claims()
    if oc:
        print(f"  claims     {len(oc)} open (mk claims)")
    return 0


def cursor_path() -> Path:
    return SHARED / "cursors" / f"{AGENT}.json"


def unseen() -> dict:
    """Rows of every feed that are new for this agent and not its own."""
    try:
        seen = json.loads(cursor_path().read_text())
    except (OSError, ValueError):
        seen = {}
    out = {}
    for name, path in FEEDS.items():
        all_rows = read_jsonl(path)
        fresh = all_rows[seen.get(name, 0):]
        if name == "messages":
            fresh = [m for m in fresh if m.get("from") != AGENT and m.get("to") in ("all", AGENT)]
        else:
            fresh = [r for r in fresh if (r.get("agent") or r.get("from")) != AGENT]
        out[name] = (fresh, len(all_rows))
    return out


def inbox(args) -> int:
    need_agent()
    new = unseen()
    if args.all:
        new = {name: ([r for r in read_jsonl(path) if name != "messages" or r.get("to") in ("all", AGENT)], len(read_jsonl(path))) for name, path in FEEDS.items()}
    shown = 0
    for m in new["messages"][0]:
        print(f"message  [{m['hours']:5.2f} h {m['from']}{' -> you' if m.get('to') == AGENT else ''}] {m['text']}"); shown += 1
    for r in new["results"][0]:
        value = f"{r['value']:.4g}" if r.get("value") is not None else "-"
        print(f"result   [{r['hours']:5.2f} h {r.get('agent', '?')}] {r['sid']} {r['status']} {value}: {r['title']} ({r.get('commit') or ''})"); shown += 1
    for n in new["notes"][0]:
        print(f"note     [{n['hours']:5.2f} h {n.get('agent', '?')}] {n['text']}"); shown += 1
    for m in new["memory"][0]:
        print(f"memory   [{m['hours']:5.2f} h {m['from']}] {m['text']}"); shown += 1
    for cl in new["claims"][0]:
        if cl.get("status") == "open":
            print(f"claim    [{cl['hours']:5.2f} h {cl['from']}] {cl['id']} {cl['text']}")
        else:
            print(f"released [{cl['hours']:5.2f} h {cl['from']}] {cl['id']} {cl.get('result', '')}")
        shown += 1
    if not shown:
        print("nothing new")
    cursor_path().parent.mkdir(parents=True, exist_ok=True)
    cursor_path().write_text(json.dumps({name: total for name, (_, total) in new.items()}))
    return 0


def footer() -> None:
    if not AGENT or not (RUN / "run.json").exists():
        return
    with contextlib.suppress(Exception):
        new = unseen()
        parts = [f"{len(rows_)} {name}" for name, (rows_, _) in new.items() if rows_]
        if parts:
            print(f"[mk] new for you: {', '.join(parts)}; run `mk inbox`")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--title", required=True)
    s.add_argument("--hypothesis", required=True, help="what you changed, why it should help, which number should move by how much")
    s.add_argument("--category", default="other")
    s.add_argument("--quick", action="store_true", help="a shorter evaluation, logged but never ranked")
    s.set_defaults(fn=submit)
    sub.add_parser("board").set_defaults(fn=board)
    n = sub.add_parser("note")
    n.add_argument("text")
    n.set_defaults(fn=note)
    g = sub.add_parser("gpu", help="run a command on the GPU, alone (swarm runs)")
    g.add_argument("--max-min", type=float, default=20.0)
    g.add_argument("cmd", nargs=argparse.REMAINDER)
    g.set_defaults(fn=gpu)
    p = sub.add_parser("post")
    p.add_argument("text")
    p.add_argument("--to", default=None)
    p.set_defaults(fn=post)
    i = sub.add_parser("inbox")
    i.add_argument("--all", action="store_true")
    i.set_defaults(fn=inbox)
    cl = sub.add_parser("claim")
    cl.add_argument("text")
    cl.set_defaults(fn=claim)
    sub.add_parser("claims").set_defaults(fn=claims)
    r = sub.add_parser("release")
    r.add_argument("id")
    r.add_argument("--result", default="")
    r.set_defaults(fn=release)
    m = sub.add_parser("remember")
    m.add_argument("text")
    m.set_defaults(fn=remember)
    sub.add_parser("memory").set_defaults(fn=memory)
    sub.add_parser("who").set_defaults(fn=who)
    args = ap.parse_args()
    rc = args.fn(args)
    if args.cmd != "inbox":
        footer()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
