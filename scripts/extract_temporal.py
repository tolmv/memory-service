"""Extract the temporal-reasoning cases (13 fails + 8 passers from the 128 run) into
per-case readable files for forensic analysis.

For each case: question, gold, question_date, and the ANSWER sessions (where has_answer
turns live) with their session dates and FULL content. Crucially also computes the
date-delta between question_date and each answer-session date — for relative-time golds
("4 weeks ago") this mechanically shows whether the answer is DERIVABLE from the data
(event date = session date), isolating data-availability from pipeline loss.
"""
from __future__ import annotations

import json
import os
from datetime import datetime

DATA = "data/longmemeval_s_cleaned.json"
OUTDIR = "/tmp/tcases"
MSG_CAP = 2500

FAILS = [
    "gpt4_1e4a8aec", "gpt4_7abb270c", "71017276", "gpt4_d6585ce8", "gpt4_7f6b06db",
    "gpt4_1e4a8aeb", "71017277", "gpt4_fe651585", "gpt4_6dc9b45b", "gpt4_a1b77f9c",
    "6e984301", "gpt4_e061b84f", "gpt4_88806d6e",
]
PASSERS = [
    "gpt4_fa19884d", "bbf86515", "d01c6aa8", "c9f37c46", "gpt4_e414231e",
    "9a707b81", "9a707b82", "eac54adc",
]


def parse_dt(s: str):
    """LongMemEval date: 'YYYY/MM/DD (Day) HH:MM' or date-only."""
    if not s:
        return None
    import re
    m = re.match(r"\s*(\d{4})/(\d{1,2})/(\d{1,2})", s)
    if not m:
        return None
    return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    data = json.load(open(DATA))
    by_id = {ex.get("question_id"): ex for ex in data}

    index = []
    for passed, group in ((False, FAILS), (True, PASSERS)):
        for qid in group:
            ex = by_id.get(qid)
            if ex is None:
                continue
            sess_ids = ex.get("haystack_session_ids") or []
            sessions = ex.get("haystack_sessions") or []
            dates = ex.get("haystack_dates") or []
            ans_ids = set(ex.get("answer_session_ids") or [])
            qdate = ex.get("question_date")
            qdt = parse_dt(qdate)

            idmap = {
                sid: (sessions[i] if i < len(sessions) else None,
                      dates[i] if i < len(dates) else None)
                for i, sid in enumerate(sess_ids)
            }

            lines = []
            lines.append(f"question_id: {qid}")
            lines.append(f"passed_in_128_run: {passed}")
            lines.append(f"question_type: {ex.get('question_type')}")
            lines.append(f"QUESTION: {ex.get('question')}")
            lines.append(f"GOLD ANSWER: {ex.get('answer')}")
            lines.append(f"question_date: {qdate}")
            lines.append(f"n_haystack_sessions: {len(sessions)}")
            lines.append(f"answer_session_ids ({len(ans_ids)}): {sorted(ans_ids)}")
            lines.append("")
            lines.append("=== ANSWER SESSIONS (the evidence; date = the event's date) ===")
            for sid in ex.get("answer_session_ids") or []:
                msgs, sdate = idmap.get(sid, (None, None))
                sdt = parse_dt(sdate)
                delta = ""
                if qdt and sdt:
                    d = (qdt - sdt).days
                    delta = f"  [delta from question_date: {d} days = {d/7:.1f} weeks = {d/30.4:.1f} months]"
                lines.append("")
                lines.append(f"--- session {sid}  date={sdate}{delta} ---")
                if not msgs:
                    lines.append("  (session content not found)")
                    continue
                for m in msgs:
                    flag = " <<HAS_ANSWER>>" if m.get("has_answer") else ""
                    content = (m.get("content") or "")[:MSG_CAP]
                    lines.append(f"  [{m.get('role')}]{flag} {content}")

            path = os.path.join(OUTDIR, f"{qid}.txt")
            with open(path, "w") as f:
                f.write("\n".join(lines))
            index.append((qid, passed, ex.get("question"), ex.get("answer"), qdate, len(ans_ids)))

    # index file
    with open(os.path.join(OUTDIR, "_index.txt"), "w") as f:
        f.write("qid | passed | question | gold | question_date | n_answer_sessions\n")
        for qid, passed, q, a, qd, n in index:
            f.write(f"{qid} | {passed} | {str(q)[:70]} | {str(a)[:50]} | {qd} | {n}\n")

    print(f"wrote {len(index)} case files to {OUTDIR}/")
    print(f"  fails: {len([1 for _,p,*_ in index if not p])}, passers: {len([1 for _,p,*_ in index if p])}")


if __name__ == "__main__":
    main()
