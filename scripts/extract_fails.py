"""Extract failing (and contrasting passing) LongMemEval examples for the 3 weak
categories into a compact JSON + human-readable summary, so analysis agents don't
have to load the 265MB haystack file.

Pulls: question, gold answer, question_date, question_type, answer_session_ids, and
the text (role+content, capped) of the ANSWER sessions (where the evidence lives),
plus haystack size. Writes /tmp/lme_fails_extract.json and /tmp/lme_fails_summary.txt.
"""
from __future__ import annotations

import json

DATA = "data/longmemeval_s_cleaned.json"
OUT_JSON = "/tmp/lme_fails_extract.json"
OUT_TXT = "/tmp/lme_fails_summary.txt"
MSG_CAP = 600  # chars per message content

# id -> verdict (False = failed). From res/lme_results128.jsonl.
TARGETS = {
    # single-session-assistant
    "4388e9dd": False, "e8a79c70": False, "8aef76bc": False, "fca762bc": False,
    "41275add": False, "7161e7e2": False, "eaca4986": False, "1de5cff2": False,
    "ceb54acb": False, "b759caee": False, "5809eb10": False, "a40e080f": False,
    "65240037": False, "352ab8bd": False, "51b23612": False, "1d4da289": False,
    "8752c811": False, "1b9b7252": True, "71a3fd6b": True, "16c90bf4": True,
    "28bcfaac": True,
    # multi-session
    "720133ac": False, "55241a1f": False, "gpt4_15e38248": False, "gpt4_31ff4165": False,
    "37f165cf": False, "a11281a2": False, "92a0aa75": False, "67e0d0f2": False,
    "gpt4_372c3eed_abs": False, "edced276": False, "73d42213": False, "4bc144e2": False,
    "87f22b4a": False, "d6062bb9": False, "46a3abf7": False, "gpt4_d12ceb0e": False,
    "4adc0475": True, "80ec1f4f": True, "681a1674": True, "6c49646a": True,
    "a96c20ee": True, "2e6d26dc": True,
    # temporal-reasoning
    "gpt4_1e4a8aec": False, "71017276": False, "gpt4_7abb270c": False, "gpt4_d6585ce8": False,
    "gpt4_1e4a8aeb": False, "gpt4_7f6b06db": False, "gpt4_e414231e": False, "71017277": False,
    "gpt4_fe651585": False, "gpt4_6dc9b45b": False, "gpt4_a1b77f9c": False, "6e984301": False,
    "gpt4_e061b84f": False, "gpt4_88806d6e": False, "bbf86515": True, "gpt4_fa19884d": True,
    "d01c6aa8": True, "c9f37c46": True, "9a707b81": True, "9a707b82": True, "eac54adc": True,
}


def main() -> None:
    with open(DATA, "r") as f:
        data = json.load(f)

    by_id = {ex.get("question_id"): ex for ex in data}
    out = []
    for qid, passed in TARGETS.items():
        ex = by_id.get(qid)
        if ex is None:
            out.append({"question_id": qid, "MISSING": True, "passed": passed})
            continue
        sess_ids = ex.get("haystack_session_ids") or []
        sessions = ex.get("haystack_sessions") or []
        dates = ex.get("haystack_dates") or []
        ans_ids = ex.get("answer_session_ids") or []
        idmap = {sid: (sessions[i] if i < len(sessions) else None,
                       dates[i] if i < len(dates) else None)
                 for i, sid in enumerate(sess_ids)}
        ans_sessions = []
        for sid in ans_ids:
            msgs, date = idmap.get(sid, (None, None))
            if not msgs:
                continue
            trimmed = [{"role": m.get("role"),
                        "content": (m.get("content") or "")[:MSG_CAP],
                        "has_answer": m.get("has_answer", False)}
                       for m in msgs]
            ans_sessions.append({"session_id": sid, "date": date, "messages": trimmed})
        out.append({
            "question_id": qid,
            "passed": passed,
            "question_type": ex.get("question_type"),
            "question": ex.get("question"),
            "answer": ex.get("answer"),
            "question_date": ex.get("question_date"),
            "n_haystack_sessions": len(sessions),
            "n_answer_sessions": len(ans_ids),
            "answer_session_ids": ans_ids,
            "answer_sessions": ans_sessions,
        })

    with open(OUT_JSON, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # human summary
    lines = []
    for r in out:
        if r.get("MISSING"):
            lines.append(f"### {r['question_id']}  [MISSING IN DATA] passed={r['passed']}")
            continue
        lines.append(f"### {r['question_id']}  type={r['question_type']}  passed={r['passed']}")
        lines.append(f"Q: {r['question']}")
        lines.append(f"GOLD: {r['answer']}")
        lines.append(f"q_date={r['question_date']}  haystack={r['n_haystack_sessions']} sess  answer_sessions={r['n_answer_sessions']}")
        for s in r["answer_sessions"]:
            lines.append(f"  -- answer session {s['session_id']} (date={s['date']}) --")
            for m in s["messages"]:
                flag = " <<ANSWER>>" if m.get("has_answer") else ""
                lines.append(f"    [{m['role']}]{flag} {m['content']}")
        lines.append("")
    with open(OUT_TXT, "w") as f:
        f.write("\n".join(lines))

    print(f"wrote {len(out)} records -> {OUT_JSON} and {OUT_TXT}")
    miss = [r['question_id'] for r in out if r.get('MISSING')]
    if miss:
        print(f"MISSING ids: {miss}")


if __name__ == "__main__":
    main()
