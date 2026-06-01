"""In-process LLM token accounting for cost estimation.

The service records tokens for every extraction (flash) and embedding call here; the
admin endpoint exposes the running totals and a USD estimate. The benchmark harness
reads this before/after a run (and adds its own judge-model usage) to report cost.

Token counts come from provider usage metadata when available, else an estimate.
"""

from __future__ import annotations

import threading

from src.config import DEFAULT_MODEL_PRICING, price_for

_lock = threading.Lock()
# model -> {"calls": int, "input_tokens": int, "output_tokens": int}
_usage: dict[str, dict[str, int]] = {}


def record(model: str, *, input_tokens: int = 0, output_tokens: int = 0, calls: int = 1) -> None:
    with _lock:
        u = _usage.setdefault(model, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
        u["calls"] += int(calls)
        u["input_tokens"] += int(input_tokens or 0)
        u["output_tokens"] += int(output_tokens or 0)


def snapshot() -> dict[str, dict[str, int]]:
    with _lock:
        return {m: dict(v) for m, v in _usage.items()}


def reset() -> None:
    with _lock:
        _usage.clear()


def estimate_cost(
    usage: dict[str, dict[str, int]],
    pricing: dict[str, tuple[float, float]] | None = None,
) -> dict:
    """Return a per-model + total USD estimate for a usage snapshot."""
    pricing = pricing or DEFAULT_MODEL_PRICING
    per_model = {}
    total = 0.0
    tot_in = tot_out = tot_calls = 0
    for model, u in usage.items():
        in_p, out_p = price_for(model, pricing)
        cost = u["input_tokens"] / 1e6 * in_p + u["output_tokens"] / 1e6 * out_p
        per_model[model] = {**u, "cost_usd": round(cost, 4)}
        total += cost
        tot_in += u["input_tokens"]
        tot_out += u["output_tokens"]
        tot_calls += u["calls"]
    return {
        "per_model": per_model,
        "total_input_tokens": tot_in,
        "total_output_tokens": tot_out,
        "total_calls": tot_calls,
        "total_cost_usd": round(total, 4),
    }


def estimate_tokens(text: str) -> int:
    """Cheap token estimate when no provider metadata is available (~4 chars/token)."""
    return max(1, len(text) // 4)
