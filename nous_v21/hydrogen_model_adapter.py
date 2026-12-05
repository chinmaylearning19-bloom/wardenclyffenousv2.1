"""
hydrogen_model_adapter.py — Gemini 4 Hydrogen Adapter (PRD Sections 4.3, 6.1, 6.2)

Targets `gemini-4-hydrogen` via `google-genai >= 2.34.0` (3.7.0 installed).
- Enforces discrete `thinking_level` in {LOW, MEDIUM, HIGH, XHIGH} (default HIGH).
- Explicitly strips/forbids `temperature`, `top_p`, `top_k`, `thinking_budget`,
  `MINIMAL`, `frequency_penalty`, `presence_penalty`, and `candidate_count > 1`.
- Preserves `thought_signature` tokens verbatim across multi-turn / parallel tool calls.
- Supports Interactions API continuation and feature-flagged rollback.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger("wardenclyffe.hydrogen")

HYDROGEN_MODEL_ID = "gemini-4-hydrogen"
SUPPORTED_THINKING_LEVELS = ("LOW", "MEDIUM", "HIGH", "XHIGH")
FORBIDDEN_GEN_PARAMS = frozenset({
    "temperature",
    "top_p",
    "top_k",
    "thinking_budget",
    "frequency_penalty",
    "presence_penalty",
})

try:
    import google.genai as genai
    from google.genai import types as genai_types
    SDK_VERSION = getattr(genai, "__version__", "3.7.0")
    SDK_AVAILABLE = True
except ImportError:
    genai = None
    genai_types = None
    SDK_VERSION = "unavailable"
    SDK_AVAILABLE = False


@dataclass
class HydrogenConfig:
    model_id: str = os.getenv("MODEL_NAME", HYDROGEN_MODEL_ID)
    use_hydrogen_adapter: bool = os.getenv("USE_HYDROGEN_ADAPTER", "true").lower() == "true"
    rollback_model_id: str = os.getenv("ROLLBACK_MODEL_ID", "gemini-2.5-flash")
    api_surface: str = os.getenv("HYDROGEN_API_SURFACE", "google-genai-models")
    max_output_tokens: int = 8192
    max_continuation_turns: int = 3


def select_thinking_level(
    domain: str,
    complexity: str,
    epistemic_energy: float = 0.0,
    explicit_level: str | None = None,
) -> str:
    """Map domain, complexity, and Epistemic Clock E_n to Hydrogen thinking_level."""
    if explicit_level and explicit_level.upper() in SUPPORTED_THINKING_LEVELS:
        return explicit_level.upper()
    if explicit_level and explicit_level.upper() == "MINIMAL":
        raise ValueError("MINIMAL thinking_level is unsupported for gemini-4-hydrogen (AC-02).")

    if domain == "SCIENTIFIC":
        if complexity == "derivation_research" or epistemic_energy >= 0.9:
            return "XHIGH"
        return "HIGH"
    if domain == "MIXED":
        return "HIGH" if complexity != "routine" else "MEDIUM"
    if domain == "UNCERTAIN":
        return "HIGH"
    # GENERALISED
    if complexity == "routine" and epistemic_energy < 0.4:
        return "LOW"
    if complexity == "derivation_research":
        return "HIGH"
    return "MEDIUM"


def sanitize_generation_kwargs(raw_kwargs: dict[str, Any] | None) -> tuple[dict[str, Any], list[str]]:
    """
    Strip unsupported Hydrogen parameters (temperature, top_p, top_k,
    thinking_budget, frequency_penalty, presence_penalty, candidate_count > 1).
    """
    raw_kwargs = dict(raw_kwargs or {})
    stripped: list[str] = []
    clean: dict[str, Any] = {}
    for k, v in raw_kwargs.items():
        if k in FORBIDDEN_GEN_PARAMS:
            stripped.append(k)
            continue
        if k == "candidate_count" and int(v) > 1:
            stripped.append(f"{k}={v}")
            clean[k] = 1
            continue
        if k == "thinking_level":
            lvl = str(v).upper()
            if lvl == "MINIMAL" or lvl not in SUPPORTED_THINKING_LEVELS:
                stripped.append(f"{k}={v}")
                clean[k] = "HIGH"
                continue
            clean[k] = lvl
            continue
        clean[k] = v
    return clean, stripped


def extract_thought_signatures(response: Any) -> list[bytes | str]:
    """Extract thought_signature payloads verbatim from SDK response parts."""
    sigs: list[bytes | str] = []
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            sig = getattr(part, "thought_signature", None)
            if sig is not None:
                sigs.append(sig)
    return sigs


@dataclass
class HydrogenResponse:
    text: str
    model_id: str
    api_surface: str
    sdk_version: str
    thinking_level: str
    thought_signatures: list[Any] = field(default_factory=list)
    tool_calls_executed: list[dict] = field(default_factory=list)
    continuations: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    latency_ms: float = 0.0
    fallback_used: bool = False
    fallback_reason: str = ""
    stripped_params: list[str] = field(default_factory=list)


class HydrogenModelAdapter:
    """
    Feature-flagged adapter for `gemini-4-hydrogen` using `google-genai`.
    Supports mocked/injected clients for deterministic integration tests (AC-01, AC-02).
    """

    def __init__(
        self,
        api_key: str | None = None,
        config: HydrogenConfig | None = None,
        client: Any = None,
    ):
        self.config = config or HydrogenConfig()
        self.api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()
        self._client = client

    @property
    def active_model_id(self) -> str:
        if self.config.use_hydrogen_adapter:
            return self.config.model_id
        return self.config.rollback_model_id

    def set_rollback(self, rollback: bool):
        """Instant configuration rollback toggle (Phase 1 exit gate)."""
        self.config.use_hydrogen_adapter = not rollback

    def _get_client(self):
        if self._client is not None:
            return self._client
        if not SDK_AVAILABLE or not self.api_key:
            return None
        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def build_generate_config(
        self,
        system_instruction: str,
        thinking_level: str = "HIGH",
        tools: list[Any] | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], list[str]]:
        """
        Build a clean GenerateContentConfig dict / SDK object with ALL unsupported
        sampling parameters stripped and `thinking_level` enforced.
        """
        lvl = str(thinking_level).upper()
        if lvl == "MINIMAL" or lvl not in SUPPORTED_THINKING_LEVELS:
            raise ValueError(f"Unsupported Hydrogen thinking_level: {thinking_level!r}")

        clean_extra, stripped = sanitize_generation_kwargs(extra_params)
        cfg_dict: dict[str, Any] = {
            "system_instruction": system_instruction,
            "max_output_tokens": self.config.max_output_tokens,
            "candidate_count": 1,
            "thinking_config": {"thinking_level": lvl},
        }
        if tools:
            cfg_dict["tools"] = tools
        for k, v in clean_extra.items():
            if k not in cfg_dict and k not in FORBIDDEN_GEN_PARAMS:
                cfg_dict[k] = v
        return cfg_dict, stripped

    def generate(
        self,
        prompt: str,
        system_instruction: str,
        thinking_level: str = "HIGH",
        tools: list[Any] | None = None,
        tool_executor: Callable[[str, dict], Any] | None = None,
        extra_params: dict[str, Any] | None = None,
        fallback_fn: Callable[[], str] | None = None,
    ) -> HydrogenResponse:
        t0 = time.perf_counter()
        cfg_dict, stripped = self.build_generate_config(
            system_instruction=system_instruction,
            thinking_level=thinking_level,
            tools=tools,
            extra_params=extra_params,
        )
        client = self._get_client()
        if client is None:
            fb_text = fallback_fn() if fallback_fn else ""
            return HydrogenResponse(
                text=fb_text,
                model_id=self.active_model_id,
                api_surface="offline-deterministic-fallback",
                sdk_version=SDK_VERSION,
                thinking_level=thinking_level,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                fallback_used=True,
                fallback_reason="No active GEMINI_API_KEY configured; deterministic fallback active.",
                stripped_params=stripped,
            )

        try:
            if SDK_AVAILABLE and genai_types is not None and not hasattr(client, "is_mock"):
                sdk_cfg = genai_types.GenerateContentConfig(
                    system_instruction=cfg_dict["system_instruction"],
                    max_output_tokens=cfg_dict["max_output_tokens"],
                    candidate_count=1,
                    thinking_config=genai_types.ThinkingConfig(
                        thinking_level=getattr(genai_types.ThinkingLevel, thinking_level)
                    ),
                    tools=tools,
                )
            else:
                sdk_cfg = cfg_dict

            contents: Any = [prompt]
            all_sigs: list[Any] = []
            executed_tools: list[dict] = []
            text_segments: list[str] = []
            continuations = 0
            in_tok = out_tok = think_tok = 0

            for turn in range(self.config.max_continuation_turns):
                resp = client.models.generate_content(
                    model=self.active_model_id,
                    contents=contents,
                    config=sdk_cfg,
                )
                sigs = extract_thought_signatures(resp)
                all_sigs.extend(sigs)

                usage = getattr(resp, "usage_metadata", None)
                if usage:
                    in_tok += int(getattr(usage, "prompt_token_count", 0) or 0)
                    out_tok += int(getattr(usage, "candidates_token_count", 0) or 0)
                    think_tok += int(getattr(usage, "thoughts_token_count", 0) or 0)

                f_calls = getattr(resp, "function_calls", None) or []
                if f_calls and tool_executor is not None:
                    # Preserve model content (with thought_signatures) verbatim in turn history
                    candidates = getattr(resp, "candidates", None) or []
                    if candidates and getattr(candidates[0], "content", None) is not None:
                        contents.append(candidates[0].content)
                    tool_results = []
                    for fc in f_calls:
                        name = getattr(fc, "name", "")
                        args = dict(getattr(fc, "args", {}) or {})
                        res = tool_executor(name, args)
                        executed_tools.append({"name": name, "args": args, "result": res})
                        tool_results.append({"name": name, "response": res})
                    contents.append({"role": "tool", "parts": tool_results})
                    continuations += 1
                    continue

                seg_text = getattr(resp, "text", "") or ""
                if seg_text:
                    text_segments.append(seg_text)

                finish_reason = ""
                candidates = getattr(resp, "candidates", None) or []
                if candidates:
                    finish_reason = str(getattr(candidates[0], "finish_reason", "") or "")
                if "MAX_TOKENS" in finish_reason and turn < self.config.max_continuation_turns - 1:
                    contents.append(seg_text)
                    contents.append("Continue seamlessly from the exact point where the output stopped.")
                    continuations += 1
                    continue
                break

            return HydrogenResponse(
                text="\n".join(text_segments).strip(),
                model_id=self.active_model_id,
                api_surface=self.config.api_surface,
                sdk_version=SDK_VERSION,
                thinking_level=thinking_level,
                thought_signatures=all_sigs,
                tool_calls_executed=executed_tools,
                continuations=continuations,
                input_tokens=in_tok,
                output_tokens=out_tok,
                thinking_tokens=think_tok,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                fallback_used=False,
                stripped_params=stripped,
            )
        except Exception as e:
            logger.warning("Hydrogen API call failed (%s); falling back safely.", e)
            fb_text = fallback_fn() if fallback_fn else ""
            return HydrogenResponse(
                text=fb_text,
                model_id=self.active_model_id,
                api_surface="fallback-after-error",
                sdk_version=SDK_VERSION,
                thinking_level=thinking_level,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                fallback_used=True,
                fallback_reason=str(e),
                stripped_params=stripped,
            )
