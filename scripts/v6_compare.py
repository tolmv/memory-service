"""v6 chunked-ingest A/B: control (lme-) vs chunk (lmechunk-), same recall config.

Both arms ran under v5 recall defaults; the only difference is INGEST_CHUNKING for the
chunk arm. Reports per-bucket accuracy + clean flips (chunk vs control).
"""
import json


def load(path):
    d = {}
    for ln in open(path):
        ln = ln.strip()
        if not ln:
            continue
        r = json.loads(ln)
        if "correct" in r:
            d[r["question_id"]] = r
    return d


control = load("res/v6/control.jsonl")
chunk = load("res/v6/chunk.jsonl")
# v5 baseline on the same slice (BC_synth from the v5 sweep) for context
try:
    v5 = load("res/v4/BC_synth.jsonl")
except FileNotFoundError:
    v5 = {}

ids = sorted(control)
qt = {q: control[q]["question_type"] for q in ids}
buckets = ["single-session-assistant", "multi-session", "temporal-reasoning"]


def acc(d, qs):
    return sum(1 for q in qs if d.get(q, {}).get("correct"))


hdr = f"{'bucket':<26}{'n':>4}{'control':>10}{'chunk':>8}{'Δ':>5}"
print(hdr)
print("-" * len(hdr))
tn = tc = tk = 0
for b in buckets:
    qs = [q for q in ids if qt[q] == b]
    n = len(qs)
    tn += n
    c = acc(control, qs)
    k = acc(chunk, qs)
    tc += c
    tk += k
    print(f"{b:<26}{n:>4}{f'{c}/{n}':>10}{f'{k}/{n}':>8}{k-c:>+5}")
print("-" * len(hdr))
print(f"{'TOTAL':<26}{tn:>4}{f'{tc}/{tn}':>10}{f'{tk}/{tn}':>8}{tk-tc:>+5}")
print(f"{'  %':<26}{'':>4}{tc/tn:>9.0%}{tk/tn:>8.0%}")

fixed = [q for q in ids if chunk.get(q, {}).get("correct") and not control.get(q, {}).get("correct")]
regr = [q for q in ids if control.get(q, {}).get("correct") and not chunk.get(q, {}).get("correct")]
print(f"\nchunk vs control:  +{len(fixed)} / -{len(regr)}")
print(f"  FIXED:     {fixed}")
print(f"  REGRESSED: {regr}")

# the v6 targets: the retrieval-loss qids from scripts/v5_probe.py (retr=.)
targets = ["7161e7e2", "55241a1f", "37f165cf", "71017277"]
print("\nv6 retrieval-loss targets (were retr=. in v5_probe):")
for q in targets:
    cc = "OK" if control.get(q, {}).get("correct") else "MISS"
    kk = "OK" if chunk.get(q, {}).get("correct") else "MISS"
    print(f"  {q:<14} control={cc:<5} chunk={kk}")
