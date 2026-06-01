"""Compare v4 recall-lever sweep configs against the v3.1 baseline, per bucket.

Reads res/v4/{off,A_asof,B_fullturn,C_agg,ALL}.jsonl and the v3.1 paired baseline
res/lme_v31_slice.jsonl. Prints accuracy per bucket per config + clean flips vs the
'off' control (which re-confirms v3.1 on the same ingested data).
"""
import json
import os

CONFIGS = ["off", "A_asof", "B_fullturn", "C_agg", "ALL"]
BUCKETS = ["single-session-assistant", "multi-session", "temporal-reasoning"]


def load(path):
    d = {}
    if not os.path.exists(path):
        return d
    for ln in open(path):
        ln = ln.strip()
        if not ln:
            continue
        r = json.loads(ln)
        if "correct" in r:
            d[r["question_id"]] = r
    return d


baseline = load("res/lme_v31_slice.jsonl")  # prior accepted state
data = {c: load(f"res/v4/{c}.jsonl") for c in CONFIGS}

# qids present in the 'off' run define the slice
ids = sorted(data["off"].keys()) or sorted(baseline.keys())
qtype = {q: (data["off"].get(q) or baseline.get(q, {})).get("question_type") for q in ids}
ids_by_bucket = {b: [q for q in ids if qtype.get(q) == b] for b in BUCKETS}


def acc(d, qs):
    return sum(1 for q in qs if d.get(q, {}).get("correct"))


present = [c for c in CONFIGS if data[c]]
hdr = f"{'bucket':<26}{'n':>4}{'v3.1':>8}" + "".join(f"{c:>12}" for c in present)
print(hdr)
print("-" * len(hdr))
tot = {c: 0 for c in present}
tot_n = tot_b = 0
for b in BUCKETS:
    qs = ids_by_bucket[b]
    n = len(qs)
    bl = acc(baseline, qs)
    tot_n += n
    tot_b += bl
    row = f"{b:<26}{n:>4}{f'{bl}/{n}':>8}"
    for c in present:
        a = acc(data[c], qs)
        tot[c] += a
        row += f"{f'{a}/{n}':>12}"
    print(row)
print("-" * len(hdr))
row = f"{'TOTAL':<26}{tot_n:>4}{f'{tot_b}/{tot_n}':>8}"
for c in present:
    row += f"{f'{tot[c]}/{tot_n}':>12}"
print(row)
row = f"{'  as %':<26}{'':>4}{tot_b/tot_n:>7.0%}"
for c in present:
    row += f"{tot[c]/tot_n:>12.0%}"
print(row)

# clean flips of each config vs the 'off' control
off = data["off"]
print("\n=== flips vs 'off' control (isolates each lever) ===")
for c in present:
    if c == "off":
        continue
    fixed = [q for q in ids if data[c].get(q, {}).get("correct") and not off.get(q, {}).get("correct")]
    regr = [q for q in ids if off.get(q, {}).get("correct") and not data[c].get(q, {}).get("correct")]
    print(f"  {c:<12} +{len(fixed)} / -{len(regr)}   FIXED {fixed}  REGRESSED {regr}")
