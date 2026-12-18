#!/usr/bin/env python3
"""The usage watchdog of a swarm run (autoresearch/launch_swarm.sh starts it; it can also be started by hand).

    python3 autoresearch/swarm_watchdog.py RUN_DIR [--stop-at 0.9] [--every 120]

Claude Code writes `rate_limit_event`s into each agent's stream-json log with the account's usage windows: `seven_day`
(all models) and, for some models, a window of that model's own (`seven_day_overage_included` appears in the Fable
agents' events). Every --every seconds this reads each agent's newest event:

  - a window of the agent's own at or above --stop-at stops that agent: RUN/agents/NAME/STOP, its loop and its session
    are ended, the others go on;
  - `seven_day` at or above --stop-at stops every agent: RUN/STOP, every session is ended.

Every reading is appended to RUN/usage.log. Standard library only.
"""
import argparse
import json
import os
import signal
import time
from pathlib import Path


def newest_event(agent_dir: Path):
    logs = sorted(agent_dir.glob("agent-*.jsonl"), key=lambda p: int(p.stem.split("-")[1]))
    for log in reversed(logs):
        found = None
        with open(log, errors="replace") as f:
            for line in f:
                if '"rate_limit_event"' in line:
                    try:
                        found = json.loads(line)
                    except ValueError:
                        pass
        if found:
            return {k: v.get("utilization") or 0.0 for k, v in (found["rate_limit_info"].get("unifiedWindows") or {}).items()}
    return None


def kill(pid: int, sig=signal.SIGTERM) -> None:
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def ppid(pid: int) -> int | None:
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        return None


def stop_agent(agent_dir: Path, why: str, loop_too: bool) -> None:
    (agent_dir / "STOP").write_text(why + "\n")
    try:
        session = int((agent_dir / "session.pid").read_text())
    except (OSError, ValueError):
        return
    loop = ppid(session)
    if loop_too and loop:
        kill(loop)  # the agent's loop in launch_swarm.sh, so that it starts no new session
    kill(session)   # timeout(1), which passes the signal to claude


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--stop-at", type=float, default=0.9)
    ap.add_argument("--every", type=float, default=120.0)
    args = ap.parse_args()
    run = Path(args.run)
    while True:
        if (run / "STOP").exists():
            return 0
        readings = {}
        for d in sorted(p for p in (run / "agents").iterdir() if p.is_dir()):
            if (d / "STOP").exists():
                continue
            w = newest_event(d)
            if w is None:
                continue
            readings[d.name] = w
            own = {k: v for k, v in w.items() if k != "seven_day"}
            if own and max(own.values()) >= args.stop_at:
                stop_agent(d, f"its model's weekly usage {own} >= {args.stop_at}", loop_too=True)
        with open(run / "usage.log", "a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {json.dumps(readings)}\n")
        total = max((w.get("seven_day", 0.0) for w in readings.values()), default=0.0)
        if total >= args.stop_at:
            (run / "STOP").write_text(f"weekly usage (all models) {total} >= {args.stop_at}\n")
            for d in (run / "agents").iterdir():
                if d.is_dir():
                    stop_agent(d, "the run stopped", loop_too=False)
            return 0
        if all((d / "STOP").exists() for d in (run / "agents").iterdir() if d.is_dir()):
            return 0
        time.sleep(args.every)


if __name__ == "__main__":
    raise SystemExit(main())
