"""LLM access: Gemini embeddings (google-genai) + pydantic-ai extraction agent.

Everything degrades gracefully: with no API key (or on any provider error) embeddings
return None and extraction returns [], so the service keeps working in lexical mode.
"""

from __future__ import annotations

import asyncio
import logging

import numpy as np

from src import usage
from src.config import get_settings
from src.models import ExtractionResult, StatementOut
from src.prompts import (
    QUERY_DECOMPOSE_SYSTEM_PROMPT,
    SYNTHESIS_SYSTEM_PROMPT,
    build_decompose_prompt,
    build_synthesis_user_prompt,
    extraction_system_prompt,
)

logger = logging.getLogger(__name__)

_EMBED_BATCH = 100


def _l2_normalize(vec: list[float]) -> list[float]:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr.tolist()
    return (arr / norm).tolist()


class LLM:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.enabled = self.settings.llm_enabled
        self._genai_client = None
        self._embed_types = None
        self._agent = None
        self._agent_failed = False

    # -- embeddings ---------------------------------------------------------
    def _retry_http_options(self, types):
        """HttpOptions enabling the SDK's built-in retry (tenacity) on rate limits.

        Without explicit retry_options the google-genai client does NOT retry
        (retry_args(None) → stop_after_attempt(1)). We turn it on so 429/5xx are
        retried with exponential backoff instead of silently dropping data."""
        s = self.settings
        return types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                attempts=s.llm_retry_attempts,
                initial_delay=s.llm_retry_initial_delay,
                max_delay=s.llm_retry_max_delay,
                exp_base=2,
                jitter=1,
                # http_status_codes left None → SDK default (408/429/500/502/503/504).
            )
        )

    def _client(self):
        if self._genai_client is None:
            from google import genai
            from google.genai import types

            self._genai_client = genai.Client(
                api_key=self.settings.google_api_key,
                http_options=self._retry_http_options(types),
            )
            self._embed_types = types
        return self._genai_client

    async def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float] | None]:
        client = self._client()
        types = self._embed_types
        # NOTE: gemini-embedding-001 rejects output_dimensionality + task_type together
        # (400). We need the 1024-dim output to match the schema, so we drop task_type.
        resp = await client.aio.models.embed_content(
            model=self.settings.embedding_model,
            contents=texts,
            config=types.EmbedContentConfig(output_dimensionality=self.settings.embed_dim),
        )
        # Embeddings are billed per input token; the response carries no usage, so estimate.
        usage.record(
            self.settings.embedding_model,
            input_tokens=sum(usage.estimate_tokens(t) for t in texts),
            calls=1,
        )
        out: list[list[float] | None] = []
        for emb in resp.embeddings:
            values = list(emb.values)
            # Gemini recommends normalizing when output_dimensionality != 3072.
            if self.settings.embed_dim != 3072:
                values = _l2_normalize(values)
            out.append(values)
        return out

    async def embed(
        self, texts: list[str], *, task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> list[list[float] | None]:
        """Embed a list of texts. Returns a parallel list; entries are None on failure
        or when LLM is disabled."""
        if not self.enabled or not texts:
            return [None] * len(texts)
        results: list[list[float] | None] = []
        try:
            for i in range(0, len(texts), _EMBED_BATCH):
                chunk = texts[i : i + _EMBED_BATCH]
                vecs = await asyncio.wait_for(
                    self._embed_batch(chunk, task_type), timeout=self.settings.llm_timeout_s
                )
                results.extend(vecs)
            return results
        except Exception:
            # Reached only after the SDK exhausted its retries (sustained failure).
            logger.exception("Embedding failed after retries; degrading to None vectors")
            usage.record("_degraded_embed", calls=1)
            return [None] * len(texts)

    async def embed_one(self, text: str, *, task_type: str = "RETRIEVAL_QUERY") -> list[float] | None:
        res = await self.embed([text], task_type=task_type)
        return res[0] if res else None

    # -- extraction ---------------------------------------------------------
    def _build_model(self):
        # Prefer the google-genai-backed GoogleModel; fall back to the GLA GeminiModel.
        try:
            from google.genai import types
            from pydantic_ai.models.google import GoogleModel
            from pydantic_ai.providers.google import GoogleProvider

            # Pass retry-enabled http_options so extraction calls also retry on 429/5xx.
            return GoogleModel(
                self.settings.extraction_model,
                provider=GoogleProvider(
                    api_key=self.settings.google_api_key,
                    http_options=self._retry_http_options(types),
                ),
            )
        except Exception:
            import os

            os.environ.setdefault("GEMINI_API_KEY", self.settings.google_api_key or "")
            from pydantic_ai.models.gemini import GeminiModel

            return GeminiModel(self.settings.extraction_model, provider="google-gla")

    def _build_agent(self):
        from pydantic_ai import Agent

        model = self._build_model()
        # temperature=0 → as deterministic as the model allows. Extraction must be
        # stable: a job change must reliably map to `employment` so supersession fires.
        settings = {"temperature": 0.0}
        sys_prompt = extraction_system_prompt(include_events=self.settings.ingest_events)
        try:
            return Agent(
                model,
                output_type=ExtractionResult,
                system_prompt=sys_prompt,
                model_settings=settings,
            )
        except TypeError:
            # Older pydantic-ai used `result_type`.
            return Agent(
                model,
                result_type=ExtractionResult,
                system_prompt=sys_prompt,
                model_settings=settings,
            )

    def _agent_or_none(self):
        if self._agent is not None or self._agent_failed:
            return self._agent
        try:
            self._agent = self._build_agent()
        except Exception:
            logger.exception("Failed to build extraction agent; extraction disabled")
            self._agent_failed = True
            self._agent = None
        return self._agent

    async def extract(self, user_prompt: str) -> list[StatementOut]:
        if not self.enabled:
            return []
        agent = self._agent_or_none()
        if agent is None:
            return []
        try:
            result = await asyncio.wait_for(
                agent.run(user_prompt), timeout=self.settings.llm_timeout_s
            )
            self._record_agent_usage(result)
            output = getattr(result, "output", None)
            if output is None:
                output = getattr(result, "data", None)
            if output is None:
                return []
            return list(output.statements)
        except Exception:
            # Reached only after retries are exhausted (sustained failure / timeout).
            logger.exception("Extraction failed after retries; returning no statements")
            usage.record("_degraded_extract", calls=1)
            return []

    # -- multi-query decomposition (v9) -------------------------------------
    async def decompose_query(self, question: str, n: int = 5) -> list[str]:
        """Expand a compound question into focused keyword sub-queries (flash, temp 0).
        Returns [] when disabled or on error (caller falls back to the single query)."""
        if not self.enabled or not question.strip():
            return []
        try:
            from google.genai import types

            client = self._client()
            resp = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=self.settings.extraction_model,
                    contents=build_decompose_prompt(question, n),
                    config=types.GenerateContentConfig(
                        system_instruction=QUERY_DECOMPOSE_SYSTEM_PROMPT, temperature=0.0
                    ),
                ),
                timeout=self.settings.llm_timeout_s,
            )
            self._record_synth_usage(resp)
            lines = [ln.strip(" -•\t").strip() for ln in (resp.text or "").splitlines()]
            out, seen = [], set()
            for ln in lines:
                if ln and ln.lower() not in seen and len(ln) >= 3:
                    seen.add(ln.lower())
                    out.append(ln)
            return out[:n]
        except Exception:
            logger.exception("Query decomposition failed; falling back to single query")
            usage.record("_degraded_decompose", calls=1)
            return []

    # -- recall-time synthesis (v5) -----------------------------------------
    async def synthesize(
        self, question: str, passages: list[str], as_of: str | None = None
    ) -> str | None:
        """Distil the specific answer from retrieved passages, grounded strictly in
        them. `as_of` (the question's reference date) lets it resolve relative time.
        Returns None when disabled, on error, or when the model says NONE (so the caller
        never adds an ungrounded line). Uses the extraction model (flash) at temp 0."""
        if not self.enabled or not question.strip() or not passages:
            return None
        prompt = build_synthesis_user_prompt(question, passages, as_of=as_of)
        try:
            from google.genai import types

            client = self._client()
            resp = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=self.settings.extraction_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYNTHESIS_SYSTEM_PROMPT,
                        temperature=0.0,
                    ),
                ),
                timeout=self.settings.llm_timeout_s,
            )
            self._record_synth_usage(resp)
            text = (resp.text or "").strip()
            if not text or text.upper().startswith("NONE") or text.strip() == "NONE.":
                return None
            return text
        except Exception:
            logger.exception("Recall synthesis failed; skipping (no synthesized line)")
            usage.record("_degraded_synth", calls=1)
            return None

    def _record_synth_usage(self, resp) -> None:
        try:
            um = getattr(resp, "usage_metadata", None)
            if um is None:
                return
            usage.record(
                self.settings.extraction_model,
                input_tokens=int(getattr(um, "prompt_token_count", 0) or 0),
                output_tokens=int(getattr(um, "candidates_token_count", 0) or 0),
            )
        except Exception:
            pass

    def _record_agent_usage(self, result) -> None:
        """Pull token counts out of a pydantic-ai run result (field names vary by version)."""
        try:
            u = result.usage() if callable(getattr(result, "usage", None)) else None
            if u is None:
                return
            inp = getattr(u, "input_tokens", None)
            if inp is None:
                inp = getattr(u, "request_tokens", 0)
            out = getattr(u, "output_tokens", None)
            if out is None:
                out = getattr(u, "response_tokens", 0)
            usage.record(self.settings.extraction_model, input_tokens=inp or 0, output_tokens=out or 0)
        except Exception:
            pass


_llm: LLM | None = None


def get_llm() -> LLM:
    global _llm
    if _llm is None:
        _llm = LLM()
    return _llm
