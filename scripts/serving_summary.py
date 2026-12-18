"""Print serving_suite.sh results side by side: python scripts/serving_summary.py OUT_DIR [OUT_DIR ...]"""
import json, sys
from pathlib import Path
dirs = [Path(d) for d in sys.argv[1:]]
def load(d, n):
    p = d / f"{n}.json"
    return json.loads(p.read_text()) if p.exists() else None
def med(x):
    return x.get("median") if isinstance(x, dict) else x
names = sorted({p.stem for d in dirs for p in d.glob("*.json")}, key=lambda n: (n.split("_")[0], len(n), n))
print("workload".ljust(18) + "".join(f"{d.name:>58s}" for d in dirs))
for n in names:
    cells = []
    for d in dirs:
        r = load(d, n)
        if r is None:
            cells.append("-"); continue
        w = r.get("workload")
        if w == "steady":
            dec = med(r.get("decode_tok_s")); b = r.get("batch") or 1
            step = 1e6 * b / dec if dec and dec == dec else float("nan")
            cells.append(f"step {step:8.0f} us  e2e {med(r.get('e2e_tok_s')):6.1f} tok/s  ttft {r.get('ttft_median_s', float('nan')):6.2f} s  p99 {r.get('tpot_p99_ms', float('nan')):5.1f} ms")
        elif w == "replay":
            s = r.get("slo") or {}; t = r.get("ttft_s") or r.get("ttft_ms") or {}
            cells.append(f"slo {s.get('share_of_planned', s.get('share', float('nan'))):.3f}  done {r.get('finished', '?')}/{r.get('planned', '?')}  ttft p50 {json.dumps(t.get('p50'))[:6]}  out {r.get('output_tok_s', float('nan')):.0f} tok/s")
        elif w == "arrivals":
            cells.append(f"ttft_ratio {json.dumps(r.get('ttft_ratio'))[:8]}  decode_kept {json.dumps(r.get('decode_kept'))[:8]}  arrival ttft {json.dumps(r.get('arrival_ttft_s') or r.get('ttft_s'))[:30]}")
        elif w == "churn":
            cells.append(f"req/s {r.get('requests_per_s', r.get('req_s', float('nan')))}  out {r.get('output_tok_s', float('nan'))} tok/s  ttft {json.dumps(r.get('ttft_s') or r.get('ttft_median_s'))[:40]}")
        else:
            cells.append(str({k: r[k] for k in list(r)[:4]})[:58])
    print(n.ljust(18) + "".join(f"{c:>58s}" for c in cells))
