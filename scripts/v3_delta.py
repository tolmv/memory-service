"""Paired before/after for the v3 recall-path fixes.

baseline = res/lme_results128.jsonl (the 128-example baseline run)
v3       = res/lme_v3_slice.jsonl   (the same qids re-run after the fixes)
Compares only on the qids present in the v3 slice, deduped by question_id.
"""
import json
from collections import defaultdict


def load(path):
    d = {}
    for ln in open(path):
        ln = ln.strip()
        if not ln:
            continue
        r = json.loads(ln)
        d[r["question_id"]] = r  # dedupe by qid
    return d


base = load("res/lme_results128.jsonl")
v3 = load("res/lme_v3_slice.jsonl")

wanted = [l.strip() for l in open("res/v3_slice_ids.txt") if l.strip() and not l.startswith("#")]
wanted_unique = list(dict.fromkeys(wanted))
dups = sorted({q for q in wanted if wanted.count(q) > 1})
missing = [q for q in wanted_unique if q not in v3]
print(f"ids file: {len(wanted)} lines, {len(wanted_unique)} unique; dup lines: {dups}")
print(f"intended but missing from v3 out: {missing}")
print(f"v3 distinct qids with verdict: {len(v3)}\n")

cats = ["single-session-assistant", "multi-session", "temporal-reasoning"]
hdr = f"{'category':<28}{'n':>4}{'baseline':>14}{'v3':>14}{'delta':>8}"
print(hdr)
print("-" * len(hdr))
tot_n = tot_b = tot_v = 0
per_cat = {}
fixed = defaultdict(list)
regress = defaultdict(list)
for cat in cats:
    ids = [q for q in v3 if v3[q]["question_type"] == cat]
    n = len(ids)
    b = sum(1 for q in ids if base.get(q, {}).get("correct"))
    v = sum(1 for q in ids if v3[q]["correct"])
    per_cat[cat] = {"n": n, "b": b, "v": v}
    tot_n += n
    tot_b += b
    tot_v += v
    db = f"{b}/{n} ({b/n:.0%})" if n else "-"
    dv = f"{v}/{n} ({v/n:.0%})" if n else "-"
    print(f"{cat:<28}{n:>4}{db:>14}{dv:>14}{(v-b):>+8}")
    for q in ids:
        bb = bool(base.get(q, {}).get("correct"))
        vv = bool(v3[q]["correct"])
        if vv and not bb:
            fixed[cat].append(q)
        if bb and not vv:
            regress[cat].append(q)
print("-" * len(hdr))
tb = f"{tot_b}/{tot_n} ({tot_b/tot_n:.0%})"
tv = f"{tot_v}/{tot_n} ({tot_v/tot_n:.0%})"
print(f"{'TOTAL':<28}{tot_n:>4}{tb:>14}{tv:>14}{(tot_v-tot_b):>+8}")

print("\n=== FIXED (MISS -> OK) ===")
for cat in cats:
    print(f"  {cat}: {fixed[cat]}")
print("=== REGRESSED (OK -> MISS) ===")
for cat in cats:
    print(f"  {cat}: {regress[cat]}")

json.dump(
    {
        "per_cat": per_cat,
        "tot": {"n": tot_n, "b": tot_b, "v": tot_v},
        "fixed": dict(fixed),
        "regressed": dict(regress),
        "missing": missing,
    },
    open("/tmp/v3_delta.json", "w"),
    indent=2,
)
print("\nwrote /tmp/v3_delta.json")
