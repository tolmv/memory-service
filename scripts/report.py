"""Per-question-type accuracy report for the LongMemEval harness."""

from __future__ import annotations

from collections import defaultdict


def print_report(records: list[dict]) -> dict:
    """records: [{question_type, correct: bool, question_id}]. Returns summary dict."""
    by_type: dict[str, list[bool]] = defaultdict(list)
    for r in records:
        by_type[r["question_type"]].append(bool(r["correct"]))

    print("\n================ LongMemEval results ================")
    print(f"{'question_type':<30} {'acc':>7}  {'correct/n':>10}")
    print("-" * 51)
    summary = {}
    for qtype in sorted(by_type):
        vals = by_type[qtype]
        correct = sum(vals)
        acc = correct / len(vals) if vals else 0.0
        summary[qtype] = {"acc": acc, "correct": correct, "n": len(vals)}
        print(f"{qtype:<30} {acc:>7.2%}  {f'{correct}/{len(vals)}':>10}")
    print("-" * 51)
    total = [c for vals in by_type.values() for c in vals]
    correct = sum(total)
    overall = correct / len(total) if total else 0.0
    summary["__overall__"] = {"acc": overall, "correct": correct, "n": len(total)}
    print(f"{'OVERALL':<30} {overall:>7.2%}  {f'{correct}/{len(total)}':>10}")
    print("=" * 51)
    return summary
