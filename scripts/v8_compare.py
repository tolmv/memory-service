"""v8 events A/B: control (lmechunk-, events off) vs events (lmeevt-, events on).
Both chunked, same recall (v5/v6 + v7 as-of). Only event-extraction differs."""
import json


def load(path):
    d = {}
    try:
        for ln in open(path):
            ln = ln.strip()
            if ln:
                r = json.loads(ln)
                if "correct" in r:
                    d[r["question_id"]] = r
    except FileNotFoundError:
        pass
    return d


control = load("res/v8/control.jsonl")
events = load("res/v8/events.jsonl")
ids = sorted(events) or sorted(control)
qt = {q: (events.get(q) or control.get(q, {})).get("question_type") for q in ids}
buckets = ["single-session-assistant", "multi-session", "temporal-reasoning"]


def acc(d, qs):
    return sum(1 for q in qs if d.get(q, {}).get("correct"))


hdr = f"{'bucket':<26}{'n':>4}{'control':>10}{'events':>9}{'Δ':>5}"
print(hdr)
print("-" * len(hdr))
tn = tc = te = 0
for b in buckets:
    qs = [q for q in ids if qt.get(q) == b]
    n = len(qs)
    tn += n
    c = acc(control, qs)
    e = acc(events, qs)
    tc += c
    te += e
    print(f"{b:<26}{n:>4}{f'{c}/{n}':>10}{f'{e}/{n}':>9}{e-c:>+5}")
print("-" * len(hdr))
print(f"{'TOTAL':<26}{tn:>4}{f'{tc}/{tn}':>10}{f'{te}/{tn}':>9}{te-tc:>+5}")
print(f"{'  %':<26}{'':>4}{tc/tn:>9.0%}{te/tn:>9.0%}")

fixed = [q for q in ids if events.get(q, {}).get("correct") and not control.get(q, {}).get("correct")]
regr = [q for q in ids if control.get(q, {}).get("correct") and not events.get(q, {}).get("correct")]
print(f"\nevents vs control:  +{len(fixed)} / -{len(regr)}")
print(f"  FIXED:     {fixed}")
print(f"  REGRESSED: {regr}")
