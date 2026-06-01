"""Three-way paired comparison on the 45-qid slice: baseline vs v3 vs v3.1."""
import json
from collections import defaultdict


def load(path):
    d = {}
    for ln in open(path):
        ln = ln.strip()
        if not ln:
            continue
        r = json.loads(ln)
        d[r["question_id"]] = r
    return d


base = load("res/lme_results128.jsonl")
v3 = load("res/lme_v3_slice.jsonl")
v31 = load("res/lme_v31_slice.jsonl")

cats = ["single-session-assistant", "multi-session", "temporal-reasoning"]
ids_by_cat = {c: sorted(q for q in v31 if v31[q]["question_type"] == c) for c in cats}


def acc(d, ids):
    return sum(1 for q in ids if d.get(q, {}).get("correct"))


hdr = f"{'category':<28}{'n':>4}{'baseline':>11}{'v3':>11}{'v3.1':>11}{'Δ(v3.1)':>9}"
print(hdr)
print("-" * len(hdr))
tn = tb = t3 = t31 = 0
rows = {}
for c in cats:
    ids = ids_by_cat[c]
    n = len(ids)
    b, x3, x31 = acc(base, ids), acc(v3, ids), acc(v31, ids)
    rows[c] = {"n": n, "b": b, "v3": x3, "v31": x31}
    tn += n
    tb += b
    t3 += x3
    t31 += x31
    print(f"{c:<28}{n:>4}{f'{b}/{n}':>11}{f'{x3}/{n}':>11}{f'{x31}/{n}':>11}{x31-b:>+9}")
print("-" * len(hdr))
print(f"{'TOTAL':<28}{tn:>4}{f'{tb}/{tn}':>11}{f'{t3}/{tn}':>11}{f'{t31}/{tn}':>11}{t31-tb:>+9}")
print(f"{'  as %':<28}{'':>4}{tb/tn:>10.0%}{t3/tn:>11.0%}{t31/tn:>11.0%}")

print("\n=== v3.1 vs baseline flips ===")
fixed = defaultdict(list)
regr = defaultdict(list)
for c in cats:
    for q in ids_by_cat[c]:
        bb = bool(base.get(q, {}).get("correct"))
        vv = bool(v31[q]["correct"])
        if vv and not bb:
            fixed[c].append(q)
        if bb and not vv:
            regr[c].append(q)
for c in cats:
    print(f"  {c}: FIXED {fixed[c]}  REGRESSED {regr[c]}")

print("\n=== per-qid (baseline / v3 / v3.1) ===")
for c in cats:
    print(f"\n### {c}")
    for q in ids_by_cat[c]:
        b = "OK" if base.get(q, {}).get("correct") else "MISS"
        x3 = "OK" if v3.get(q, {}).get("correct") else "MISS"
        x31 = "OK" if v31[q]["correct"] else "MISS"
        tag = ""
        if x31 == "OK" and b == "MISS":
            tag = "  FIXED"
        elif x31 == "MISS" and b == "OK":
            tag = "  REGRESSED"
        print(f"  {q:<22}{b:>6}{x3:>6}{x31:>6}{tag}")

json.dump({"rows": rows, "tot": {"n": tn, "b": tb, "v3": t3, "v31": t31},
           "fixed": dict(fixed), "regressed": dict(regr)},
          open("/tmp/v3_compare3.json", "w"), indent=2)
