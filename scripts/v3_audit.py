"""Full per-qid audit table: baseline vs v3, straight from the raw result files."""
import json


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

cats = ["single-session-assistant", "multi-session", "temporal-reasoning"]
for cat in cats:
    ids = sorted(q for q in v3 if v3[q]["question_type"] == cat)
    print(f"\n### {cat}  (n={len(ids)})")
    print(f"  {'qid':<22}{'baseline':>10}{'v3':>6}  flip")
    for q in ids:
        b = base.get(q)
        bb = "MISSING" if b is None else ("OK" if b["correct"] else "MISS")
        vv = "OK" if v3[q]["correct"] else "MISS"
        flip = ""
        if b is not None:
            if v3[q]["correct"] and not b["correct"]:
                flip = "  <== FIXED"
            elif b["correct"] and not v3[q]["correct"]:
                flip = "  <== REGRESSED"
        print(f"  {q:<22}{bb:>10}{vv:>6}{flip}")
    nb = sum(1 for q in ids if base.get(q) and base[q]["correct"])
    nv = sum(1 for q in ids if v3[q]["correct"])
    nmiss = sum(1 for q in ids if base.get(q) is None)
    print(f"  -> baseline {nb}/{len(ids)}, v3 {nv}/{len(ids)}, baseline-missing {nmiss}")
