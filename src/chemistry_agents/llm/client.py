"""Minimal LLM client protocol, deterministic offline mock, and OpenAI adapter.

Per Plan Rule 6 (Determinism), all eval-path LLM calls default to temperature=0.0
and record SHA-256 hashes of prompts and responses into the active TrajectoryRecorder.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, runtime_checkable

from ..telemetry.recorder import TrajectoryRecorder, get_active_recorder


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _try_parse_json(text: str) -> Optional[Dict[str, Any]]:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            stripped = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except Exception:
        return None


@dataclass
class LLMResponse:
    """Structured response from an LLMClient call."""

    content: str
    parsed_json: Optional[Dict[str, Any]]
    model: str
    prompt_sha256: str
    response_sha256: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


@runtime_checkable
class LLMClient(Protocol):
    """Protocol for LLM providers used by designers and reasoning steps."""

    model: str

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        seed: int = 0,
        response_format: str = "json",
        recorder: Optional[TrajectoryRecorder] = None,
    ) -> LLMResponse: ...


def _record_llm_call(
    recorder: Optional[TrajectoryRecorder],
    *,
    tool_name: str,
    model: str,
    temperature: float,
    seed: int,
    response: LLMResponse,
    ok: bool = True,
    error: Optional[str] = None,
) -> None:
    active = recorder or get_active_recorder()
    if active is None or not active.is_running:
        return
    active.record_tool_call(
        tool_name=tool_name,
        arguments={
            "model": model,
            "temperature": temperature,
            "seed": seed,
            "prompt_sha256": response.prompt_sha256,
        },
        returned={
            "response_sha256": response.response_sha256,
            "parsed_json": response.parsed_json,
        },
        ok=ok,
        error=error,
        duration_ms=response.latency_ms,
        cost_usd=response.cost_usd,
        tokens_in=response.tokens_in,
        tokens_out=response.tokens_out,
        is_oracle_call=False,
        implicit_step_kind="design",
    )


class MockLLMClient:
    """Deterministic offline LLM client for CI and reproducible tests.

    Supports either a static list of scripted responses (cycled deterministically)
    or a custom ``responder(system_prompt, user_prompt, seed) -> str`` callable.
    """

    def __init__(
        self,
        responses: Optional[Sequence[str | Dict[str, Any]]] = None,
        *,
        responder: Optional[Callable[[str, str, int], str | Dict[str, Any]]] = None,
        model: str = "mock-llm-v1",
        cost_per_call_usd: float = 0.0,
    ) -> None:
        self.model = model
        self._responses: List[str | Dict[str, Any]] = list(responses) if responses else []
        self._responder = responder
        self._cost_per_call_usd = float(cost_per_call_usd)
        self._call_index = 0

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        seed: int = 0,
        response_format: str = "json",
        recorder: Optional[TrajectoryRecorder] = None,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        prompt_blob = f"SYSTEM:\n{system_prompt}\nUSER:\n{user_prompt}\nSEED:{seed}"
        prompt_hash = _sha256_text(prompt_blob)

        if self._responder is not None:
            raw = self._responder(system_prompt, user_prompt, seed)
        elif self._responses:
            raw = self._responses[self._call_index % len(self._responses)]
            self._call_index += 1
        else:
            raw = {"proposals": []}

        content = json.dumps(raw, sort_keys=True) if isinstance(raw, dict) else str(raw)
        parsed = _try_parse_json(content) if response_format == "json" else None
        latency_ms = (time.perf_counter() - t0) * 1000.0

        tokens_in = max(1, len(prompt_blob.split()))
        tokens_out = max(1, len(content.split()))
        resp = LLMResponse(
            content=content,
            parsed_json=parsed,
            model=self.model,
            prompt_sha256=prompt_hash,
            response_sha256=_sha256_text(content),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=self._cost_per_call_usd,
            latency_ms=latency_ms,
        )
        _record_llm_call(
            recorder,
            tool_name="MockLLMClient.generate",
            model=self.model,
            temperature=temperature,
            seed=seed,
            response=resp,
        )
        return resp


class OpenAICompatibleClient:
    """OpenAI-compatible LLM adapter with guarded optional import and trajectory logging."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        cost_per_1k_input: float = 0.00015,
        cost_per_1k_output: float = 0.00060,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url
        self.cost_per_1k_input = cost_per_1k_input
        self.cost_per_1k_output = cost_per_1k_output
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import openai
        except ImportError as exc:
            raise ImportError(
                "openai package is required for OpenAICompatibleClient. "
                "Install with: pip install 'chemistry-agents[llm]'"
            ) from exc
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAICompatibleClient.")
        kwargs: Dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self._client = openai.OpenAI(**kwargs)
        return self._client

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        seed: int = 0,
        response_format: str = "json",
        recorder: Optional[TrajectoryRecorder] = None,
    ) -> LLMResponse:
        client = self._get_client()
        prompt_blob = f"SYSTEM:\n{system_prompt}\nUSER:\n{user_prompt}\nSEED:{seed}"
        prompt_hash = _sha256_text(prompt_blob)

        req_kwargs: Dict[str, Any] = {
            "model": self.model,
            "temperature": float(temperature),
            "seed": int(seed),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if response_format == "json":
            req_kwargs["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        completion = client.chat.completions.create(**req_kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        content = completion.choices[0].message.content or ""
        usage = getattr(completion, "usage", None)
        tokens_in = int(getattr(usage, "prompt_tokens", 0) or 0)
        tokens_out = int(getattr(usage, "completion_tokens", 0) or 0)
        cost_usd = (
            (tokens_in / 1000.0) * self.cost_per_1k_input
            + (tokens_out / 1000.0) * self.cost_per_1k_output
        )

        resp = LLMResponse(
            content=content,
            parsed_json=_try_parse_json(content) if response_format == "json" else None,
            model=self.model,
            prompt_sha256=prompt_hash,
            response_sha256=_sha256_text(content),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
        )
        _record_llm_call(
            recorder,
            tool_name="OpenAICompatibleClient.generate",
            model=self.model,
            temperature=temperature,
            seed=seed,
            response=resp,
        )
        return resp
