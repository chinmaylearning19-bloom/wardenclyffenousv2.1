"""
hydrogen_model_adapter.py — Gemini 4 Hydrogen Adapter (PRD Sections 6.1, 6.2)

Uses `google-genai >= 2.34.0` targeting `gemini-4-hydrogen` with:
  - Discrete `thinking_level` in {LOW, MEDIUM, HIGH, XHIGH} (HIGH default)
  - Unsupported parameters (`temperature`, `top_p`, `top_k`, `thinking_budget`,
    `MINIMAL`, `frequency_penalty`, `presence_penalty`, `candidate_count > 1`) stripped
  - Per-request or environment `GEMINI_API_KEY` support + live connection check
  - Verbatim `thought_signature` preservation & `MAX_TOKENS` continuation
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
    max_output_tokens: int = 8192
    max_continuation_turns: int = 3


def select_thinking_level(
    domain: str,
    complexity: str,
    explicit_level: str | None = None,
) -> str:
    """Select Hydrogen thinking_level by domain and complexity (Section 6.1)."""
    if explicit_level:
        lvl = explicit_level.upper()
        if lvl == "MINIMAL" or lvl not in SUPPORTED_THINKING_LEVELS:
            raise ValueError(f"Unsupported Hydrogen thinking_level: {explicit_level!r}")
        return lvl

    if domain == "SCIENTIFIC":
        return "XHIGH" if complexity == "derivation_research" else "HIGH"
    if domain in ("MIXED", "UNCERTAIN"):
        return "HIGH" if complexity != "routine" else "MEDIUM"
    # GENERALISED
    if complexity == "routine":
        return "LOW"
    if complexity == "derivation_research":
        return "HIGH"
    return "MEDIUM"


def sanitize_generation_kwargs(raw_kwargs: dict[str, Any] | None) -> tuple[dict[str, Any], list[str]]:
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


def extract_thought_signatures(response: Any) -> list[Any]:
    sigs: list[Any] = []
    for cand in (getattr(response, "candidates", None) or []):
        content = getattr(cand, "content", None)
        for part in (getattr(content, "parts", None) or []):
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
    continuations: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    latency_ms: float = 0.0
    fallback_used: bool = False
    fallback_reason: str = ""
    stripped_params: list[str] = field(default_factory=list)


class HydrogenModelAdapter:
    """Adapter for `gemini-4-hydrogen` via `google-genai`."""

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
        return self.config.model_id if self.config.use_hydrogen_adapter else self.config.rollback_model_id

    def set_rollback(self, rollback: bool):
        self.config.use_hydrogen_adapter = not rollback

    def has_api_key(self, override_key: str | None = None) -> bool:
        key = (override_key or self.api_key or "").strip()
        return bool(key and key != "your_gemini_api_key_here")

    def _get_client(self, override_key: str | None = None):
        if self._client is not None:
            return self._client
        key = (override_key or self.api_key or "").strip()
        if not SDK_AVAILABLE or not key or key == "your_gemini_api_key_here":
            return None
        return genai.Client(api_key=key)

    def build_generate_config(
        self,
        system_instruction: str,
        thinking_level: str = "HIGH",
        tools: list[Any] | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], list[str]]:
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

    def check_connection(self, override_key: str | None = None) -> dict:
        """Probe the configured Gemini Hydrogen API key so the UI shows live status."""
        if not self.has_api_key(override_key):
            return {
                "connected": False,
                "model_id": self.active_model_id,
                "status": "api_key_missing",
                "message": "No GEMINI_API_KEY configured. Enter your Gemini Hydrogen API key in Settings or Vercel env vars.",
            }
        client = self._get_client(override_key)
        if client is None:
            return {
                "connected": False,
                "model_id": self.active_model_id,
                "status": "sdk_unavailable",
                "message": "google-genai SDK is not available.",
            }
        try:
            if hasattr(client, "is_mock"):
                return {"connected": True, "model_id": self.active_model_id, "status": "connected", "message": "Mock client connected."}
            cfg = genai_types.GenerateContentConfig(
                max_output_tokens=32,
                candidate_count=1,
                thinking_config=genai_types.ThinkingConfig(thinking_level=genai_types.ThinkingLevel.LOW),
            )
            resp = client.models.generate_content(model=self.active_model_id, contents=["Reply with OK."], config=cfg)
            return {
                "connected": True,
                "model_id": self.active_model_id,
                "status": "connected",
                "message": f"Connected to {self.active_model_id} ({(resp.text or '').strip()[:20]})",
            }
        except Exception as e:
            return {
                "connected": False,
                "model_id": self.active_model_id,
                "status": "api_error",
                "message": str(e),
            }

    def generate(
        self,
        prompt: str,
        system_instruction: str,
        thinking_level: str = "HIGH",
        tools: list[Any] | None = None,
        tool_executor: Callable[[str, dict], Any] | None = None,
        extra_params: dict[str, Any] | None = None,
        api_key_override: str | None = None,
        fallback_fn: Callable[[str], str] | None = None,
    ) -> HydrogenResponse:
        t0 = time.perf_counter()
        cfg_dict, stripped = self.build_generate_config(
            system_instruction=system_instruction,
            thinking_level=thinking_level,
            tools=tools,
            extra_params=extra_params,
        )
        client = self._get_client(api_key_override)
        if client is None:
            reason = "GEMINI_API_KEY is missing. Set it in .env, Vercel Environment Variables, or the UI API Key box."
            fb_text = fallback_fn(reason) if fallback_fn else reason
            return HydrogenResponse(
                text=fb_text,
                model_id=self.active_model_id,
                api_surface="api-key-missing",
                sdk_version=SDK_VERSION,
                thinking_level=thinking_level,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                fallback_used=True,
                fallback_reason=reason,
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
            text_segments: list[str] = []
            continuations = 0
            in_tok = out_tok = think_tok = 0

            for turn in range(self.config.max_continuation_turns):
                resp = client.models.generate_content(
                    model=self.active_model_id,
                    contents=contents,
                    config=sdk_cfg,
                )
                all_sigs.extend(extract_thought_signatures(resp))

                usage = getattr(resp, "usage_metadata", None)
                if usage:
                    in_tok += int(getattr(usage, "prompt_token_count", 0) or 0)
                    out_tok += int(getattr(usage, "candidates_token_count", 0) or 0)
                    think_tok += int(getattr(usage, "thoughts_token_count", 0) or 0)

                f_calls = getattr(resp, "function_calls", None) or []
                if f_calls and tool_executor is not None:
                    cands = getattr(resp, "candidates", None) or []
                    if cands and getattr(cands[0], "content", None) is not None:
                        contents.append(cands[0].content)
                    tool_results = []
                    for fc in f_calls:
                        res = tool_executor(getattr(fc, "name", ""), dict(getattr(fc, "args", {}) or {}))
                        tool_results.append({"name": getattr(fc, "name", ""), "response": res})
                    contents.append({"role": "tool", "parts": tool_results})
                    continuations += 1
                    continue

                seg_text = getattr(resp, "text", "") or ""
                if seg_text:
                    text_segments.append(seg_text)

                finish_reason = ""
                cands = getattr(resp, "candidates", None) or []
                if cands:
                    finish_reason = str(getattr(cands[0], "finish_reason", "") or "")
                if "MAX_TOKENS" in finish_reason and turn < self.config.max_continuation_turns - 1:
                    contents.append(seg_text)
                    contents.append("Continue seamlessly from the exact point where the output stopped.")
                    continuations += 1
                    continue
                break

            return HydrogenResponse(
                text="\n".join(text_segments).strip(),
                model_id=self.active_model_id,
                api_surface="google-genai-models",
                sdk_version=SDK_VERSION,
                thinking_level=thinking_level,
                thought_signatures=all_sigs,
                continuations=continuations,
                input_tokens=in_tok,
                output_tokens=out_tok,
                thinking_tokens=think_tok,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                fallback_used=False,
                stripped_params=stripped,
            )
        except Exception as e:
            err_msg = str(e)
            logger.warning("Hydrogen API call failed: %s", err_msg)
            fb_text = fallback_fn(err_msg) if fallback_fn else f"Gemini Hydrogen API Error: {err_msg}"
            return HydrogenResponse(
                text=fb_text,
                model_id=self.active_model_id,
                api_surface="api-error",
                sdk_version=SDK_VERSION,
                thinking_level=thinking_level,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                fallback_used=True,
                fallback_reason=err_msg,
                stripped_params=stripped,
            )
