"""Diagnostic for v5 design: for each still-failing qid, run the real retrieval +
assembly in-process and check WHERE the gold is lost:

  retrieved_in_candidates : does the gold string appear in ANY retrieved fact/episode
                            (i.e. retrieval surfaced the right content)?
  in_assembled_context    : does the gold survive into the <=1024-token context?

If retrieved=yes but context=no → rendering/budget problem (recall-time extraction helps).
If retrieved=no               → retrieval/indexing problem (need better candidate gen).
"""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import db  # noqa: E402
from src.assembly import assemble_context  # noqa: E402
from src.llm import get_llm  # noqa: E402
from src.retrieval import retrieve  # noqa: E402

EXT = json.load(open("/tmp/lme_fails_extract.json"))
EXT = {r["question_id"]: r for r in EXT}

# still-failing after v3.1 (subset present in the weak slice / DB)
QIDS = [
    # single-session-assistant
    "1de5cff2", "fca762bc", "4388e9dd", "eaca4986", "7161e7e2", "b759caee",
    "5809eb10", "ceb54acb",
    # multi-session
    "gpt4_15e38248", "2e6d26dc", "55241a1f", "37f165cf", "67e0d0f2", "a11281a2",
    # temporal
    "gpt4_7abb270c", "gpt4_d6585ce8", "71017276", "71017277", "gpt4_7f6b06db",
]


def norm(s):
    s = "" if s is None else str(s)
    return "".join(c.lower() for c in s if c.isalnum() or c.isspace())


async def main():
    await db.open_pool()
    llm = get_llm()
    print(f"{'qid':<20}{'type':<26}{'retr':>6}{'ctx':>5}  gold")
    print("-" * 100)
    n_retr = n_ctx = 0
    for qid in QIDS:
        rec = EXT.get(qid)
        if not rec:
            print(f"{qid:<20}{'(not in extract)':<26}")
            continue
        user_id = f"lme-{qid}"
        q = rec["question"]
        gold = str(rec.get("answer", ""))
        gnorm = norm(gold)
        # short gold tokens to look for (avoid trivial matches)
        gtokens = [t for t in gnorm.split() if len(t) >= 4]
        qvec = await llm.embed_one(q, task_type="RETRIEVAL_QUERY")
        async with db.session() as s:
            result = await retrieve(s, user_id=user_id, query=q, query_vec=qvec, limit=30)
        # candidate text = all retrieved facts + episodes (raw, pre-budget)
        cand = " ".join(norm(f.row.get("fact_text", "")) for f in result.facts)
        cand += " " + " ".join(norm(e.row.get("content", "")) for e in result.episodes)
        cand += " " + " ".join(
            norm(m.get("fact_text", "")) for g in result.groups for m in g.members
        )
        ctx, _ = assemble_context(result, 1024, query=q)
        cnorm = norm(ctx)

        def hit(hay):
            if gnorm and gnorm in hay:
                return True
            # for list/multi-token gold, require >=60% of tokens present
            if gtokens:
                present = sum(1 for t in set(gtokens) if t in hay)
                return present / len(set(gtokens)) >= 0.6
            return False

        retr = hit(cand)
        inctx = hit(cnorm)
        n_retr += retr
        n_ctx += inctx
        print(f"{qid:<20}{rec['question_type']:<26}{('Y' if retr else '.'):>6}{('Y' if inctx else '.'):>5}  {gold[:50]}")
    print("-" * 100)
    print(f"retrieved_in_candidates: {n_retr}/{len(QIDS)}   in_assembled_context: {n_ctx}/{len(QIDS)}")
    print("\nReading: retr=Y ctx=. → rendering/budget loss (recall-time extraction helps).")
    print("         retr=.        → retrieval loss (need better candidate generation).")
    await db.close_pool()


asyncio.run(main())
