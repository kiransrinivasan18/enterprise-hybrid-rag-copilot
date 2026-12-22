"""Groq API client with strict Pydantic JSON Schema Structured Outputs, retry-after backoff, and model fallback."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from groq import APIStatusError, Groq, RateLimitError

from src.logging_config import get_logger
from src.schemas import LLMStructuredAnswer, RetrievedChunk

logger = get_logger(__name__)

SYSTEM_PROMPT = (
    "You are an enterprise policy, contract, and technical documentation copilot. "
    "Answer the user's question strictly using ONLY the provided context chunks. "
    "Rules:\n"
    "1. Never invent policies, numbers, pricing, specs, or dates not present in the context.\n"
    "2. If the context does not contain enough information to answer accurately, set "
    "is_answerable=false, citations=[], confidence='low', and clearly state what is missing.\n"
    "3. When answering, cite exact chunk_id values from the context and copy a short verbatim "
    "quote from each cited chunk supporting your statement.\n"
    "4. Respond with a valid JSON object matching keys: "
    '{"is_answerable": bool, "answer": str, "citations": [{"chunk_id": str, "quote": str}], '
    '"confidence": "high"|"medium"|"low"}.'
)


def make_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Normalize Pydantic JSON Schema to satisfy Groq strict:true rules recursively."""
    node = json.loads(json.dumps(schema))

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if obj.get("type") == "object" and "properties" in obj:
                obj["additionalProperties"] = False
                obj["required"] = list(obj["properties"].keys())
            obj.pop("default", None)
            obj.pop("title", None)
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(node)
    return node


def format_context_blocks(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for item in chunks:
        c = item.chunk
        page_label = f" | page={c.page}" if c.page is not None else ""
        blocks.append(
            f"[chunk_id={c.chunk_id} | org={c.org} | file={c.source_file} | "
            f"section={c.section}{page_label}]\n{c.text}"
        )
    return "\n\n---\n\n".join(blocks)


@dataclass
class LLMGenerationResult:
    parsed: LLMStructuredAnswer
    model_used: str
    tokens_used: int
    latency_ms: float


class GroqStructuredClient:
    """Rate-limit-aware Groq client targeting active Dec 2026 GPT-OSS production models."""

    def __init__(
        self,
        api_key: str,
        primary_model: str = "openai/gpt-oss-120b",
        fallback_model: str = "openai/gpt-oss-20b",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout_seconds: int = 45,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._client = Groq(api_key=api_key, timeout=timeout_seconds) if api_key else None
        self._strict_schema = make_strict_schema(LLMStructuredAnswer.model_json_schema())

    def _call_once(
        self,
        model: str,
        messages: list[dict[str, str]],
        mode: str = "strict",
    ) -> Any:
        assert self._client is not None, "GROQ_API_KEY is not configured."
        if mode == "json_object":
            response_format: dict[str, Any] = {"type": "json_object"}
        else:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "rag_structured_answer",
                    "strict": (mode == "strict"),
                    "schema": self._strict_schema,
                },
            }
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.temperature,
            "max_completion_tokens": self.max_tokens,
            "response_format": response_format,
        }
        if "gpt-oss" in model:
            kwargs["reasoning_effort"] = "low"
        return self._client.chat.completions.create(**kwargs)

    def generate_answer(self, question: str, chunks: list[RetrievedChunk]) -> LLMGenerationResult:
        if self._client is None:
            raise RuntimeError("GROQ_API_KEY is missing. Copy .env.example to .env and add your key.")

        context = format_context_blocks(chunks)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"CONTEXT:\n{context}\n\nQUESTION: {question}",
            },
        ]

        models_to_try = [self.primary_model]
        if self.fallback_model and self.fallback_model != self.primary_model:
            models_to_try.append(self.fallback_model)

        last_err: Exception | None = None
        t0 = time.perf_counter()

        for model in models_to_try:
            for attempt in range(1, self.max_retries + 1):
                try:
                    try:
                        resp = self._call_once(model, messages, mode="strict")
                    except APIStatusError as schema_err:
                        if schema_err.status_code == 400:
                            logger.warning(
                                "Strict schema returned 400; retrying with json_object",
                                extra={"extra_fields": {"model": model}},
                            )
                            resp = self._call_once(model, messages, mode="json_object")
                        else:
                            raise

                    content = resp.choices[0].message.content or "{}"
                    parsed = LLMStructuredAnswer.model_validate(json.loads(content))
                    tokens = int(getattr(resp.usage, "total_tokens", 0) or 0)
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    logger.info(
                        "Groq structured generation complete",
                        extra={
                            "extra_fields": {
                                "model": model,
                                "tokens_used": tokens,
                                "latency_ms": round(latency_ms, 1),
                                "is_answerable": parsed.is_answerable,
                            }
                        },
                    )
                    return LLMGenerationResult(
                        parsed=parsed,
                        model_used=model,
                        tokens_used=tokens,
                        latency_ms=latency_ms,
                    )

                except RateLimitError as rl_err:
                    last_err = rl_err
                    retry_after = 3.0 * attempt
                    try:
                        hdr = rl_err.response.headers.get("retry-after")
                        if hdr:
                            retry_after = min(float(hdr) + 1.0, 65.0)
                    except Exception:
                        pass
                    logger.warning(
                        "Groq rate limit hit; backing off",
                        extra={
                            "extra_fields": {
                                "model": model,
                                "attempt": attempt,
                                "sleep_s": round(retry_after, 1),
                            }
                        },
                    )
                    time.sleep(retry_after)

                except Exception as exc:
                    last_err = exc
                    logger.warning(
                        "Groq call failed",
                        extra={
                            "extra_fields": {
                                "model": model,
                                "attempt": attempt,
                                "error": str(exc)[:200],
                            }
                        },
                    )
                    if attempt < self.max_retries:
                        time.sleep(1.5 * attempt)

            logger.warning(
                "Falling back to next Groq model",
                extra={"extra_fields": {"failed_model": model}},
            )

        raise RuntimeError(f"All Groq models failed after retries: {last_err}")
