"""Unified multi-provider AI client supporting Google Gemini (google-genai)
and OpenAI ChatGPT (openai Responses API).

Features:
- Full-PDF upload once via each provider's Files API with automatic cleanup.
- Strict Structured Outputs via Pydantic schemas for both Gemini and OpenAI.
- Automatic exponential backoff retries on transient 429 / 5xx / timeout errors.
- Per-model thinking_level / reasoning.effort, PDF detail, and verbosity support.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from io import BytesIO
import json
import os
import re
import tempfile
import time
from typing import Any, Type, TypeVar

from pydantic import BaseModel

from services.model_catalog import get_model_spec, normalize_settings

T = TypeVar("T", bound=BaseModel)

_RETRYABLE_TOKENS = (
    "429",
    "rate limit",
    "rate_limit",
    "resource_exhausted",
    "quota",
    "500",
    "502",
    "503",
    "504",
    "unavailable",
    "overloaded",
    "timeout",
    "timed out",
    "connection reset",
    "temporarily",
)


@dataclass
class UploadedPDF:
    """Reference to a PDF uploaded once to either Gemini Files API or OpenAI Files API."""

    provider: str
    ref: Any  # Gemini File object or OpenAI file_id string
    name: str  # Identifier for cleanup/logging


# ── Retry helper ──────────────────────────────────────────────────────────────

def _is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status in (408, 429, 500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in _RETRYABLE_TOKENS)


def _with_retry(fn, max_attempts: int = 4):
    delay = 2.0
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_attempts or not _is_retryable(exc):
                raise
            print(f"[ai_client] Transient error (attempt {attempt}/{max_attempts}): {exc} — retrying in {delay:.1f}s")
            time.sleep(delay)
            delay = min(delay * 2.0, 20.0)


# ── Client factories ──────────────────────────────────────────────────────────

def _gemini_client():
    from google import genai

    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured on the backend.")
    return genai.Client(api_key=api_key)


def _openai_client():
    from openai import OpenAI

    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured on the backend.")
    return OpenAI(api_key=api_key, timeout=600.0)


# ── PDF upload / cleanup ──────────────────────────────────────────────────────

def upload_pdf(pdf_bytes: bytes, settings: dict[str, Any], filename: str = "document.pdf") -> UploadedPDF:
    """Upload a full PDF once to the active model's provider Files API."""
    cfg = normalize_settings(settings)
    spec = get_model_spec(cfg["model_id"])
    provider = spec["provider"]

    if provider == "gemini":
        client = _gemini_client()
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
                tf.write(pdf_bytes)
                tmp_path = tf.name

            file_ref = _with_retry(
                lambda: client.files.upload(
                    file=tmp_path,
                    config={"mime_type": "application/pdf", "display_name": filename[:120]},
                )
            )
            # Wait briefly if Google needs processing time for larger PDFs
            deadline = time.time() + 120
            while getattr(getattr(file_ref, "state", None), "name", None) == "PROCESSING":
                if time.time() > deadline:
                    raise TimeoutError(f"Timed out waiting for Gemini to process '{filename}'.")
                time.sleep(2)
                file_ref = client.files.get(name=file_ref.name)
            if getattr(getattr(file_ref, "state", None), "name", None) == "FAILED":
                raise RuntimeError(f"Gemini file processing failed for '{filename}'.")
            return UploadedPDF(provider="gemini", ref=file_ref, name=file_ref.name)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    if provider == "openai":
        client = _openai_client()
        safe_name = filename if filename.lower().endswith(".pdf") else f"{filename}.pdf"

        def _do_upload():
            return client.files.create(
                file=(safe_name, BytesIO(pdf_bytes), "application/pdf"),
                purpose="user_data",
            )

        uploaded = _with_retry(_do_upload)
        return UploadedPDF(provider="openai", ref=uploaded.id, name=uploaded.id)

    raise ValueError(f"Unsupported provider: {provider}")


def delete_uploaded_pdf(handle: UploadedPDF | None) -> None:
    """Best-effort cleanup of a temporary PDF uploaded to Gemini or OpenAI."""
    if not handle:
        return
    try:
        if handle.provider == "gemini":
            _gemini_client().files.delete(name=handle.name)
        elif handle.provider == "openai":
            _openai_client().files.delete(handle.name)
    except Exception as exc:
        print(f"[ai_client] Non-fatal cleanup error for {handle.provider} file {handle.name}: {exc}")


# ── OpenAI strict JSON schema normalization ───────────────────────────────────

def _make_openai_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Ensure a Pydantic JSON schema meets OpenAI strict json_schema rules:
    every object has additionalProperties=False and all properties listed in required."""
    out = copy.deepcopy(schema)

    def _visit(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if "$defs" in node and isinstance(node["$defs"], dict):
            for sub in node["$defs"].values():
                _visit(sub)
        if node.get("type") == "object" or "properties" in node:
            props = node.get("properties", {})
            node["additionalProperties"] = False
            node["required"] = list(props.keys())
            for prop_schema in props.values():
                _visit(prop_schema)
        if "items" in node:
            _visit(node["items"])
        for key in ("anyOf", "oneOf", "allOf"):
            if key in node and isinstance(node[key], list):
                for item in node[key]:
                    _visit(item)
        # OpenAI strict schema forbids sibling keywords alongside $ref
        if "$ref" in node and len(node) > 1:
            ref_val = node["$ref"]
            node.clear()
            node["$ref"] = ref_val

    _visit(out)
    return out


# ── JSON parsing fallback ─────────────────────────────────────────────────────

def _strip_fences(raw: str) -> str:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _parse_pydantic(raw_text: str, schema_model: Type[T]) -> T:
    cleaned = _strip_fences(raw_text)
    try:
        return schema_model.model_validate_json(cleaned)
    except Exception:
        # Try locating outermost JSON object
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            return schema_model.model_validate_json(cleaned[start : end + 1])
        raise


# ── Unified structured generation ─────────────────────────────────────────────

def generate_structured(
    prompt: str,
    schema_model: Type[T],
    settings: dict[str, Any],
    pdf_handles: list[UploadedPDF] | None = None,
) -> T:
    """Call the user's selected Gemini or OpenAI model with optional uploaded PDFs
    and return a validated Pydantic instance of `schema_model`."""
    cfg = normalize_settings(settings)
    spec = get_model_spec(cfg["model_id"])
    provider = spec["provider"]
    model_id = spec["id"]
    pdfs = pdf_handles or []

    if provider == "gemini":
        from google.genai import types

        client = _gemini_client()
        contents: list[Any] = [h.ref for h in pdfs]
        contents.append(prompt)

        config_kwargs: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": schema_model,
            "thinking_config": types.ThinkingConfig(
                thinking_level=cfg["thinking_level"],
            ),
        }
        if pdfs:
            detail_map = {
                "low": "media_resolution_low",
                "medium": "media_resolution_medium",
                "high": "media_resolution_high",
            }
            res = detail_map.get(cfg["pdf_detail"])
            if res:
                config_kwargs["media_resolution"] = res

        gen_config = types.GenerateContentConfig(**config_kwargs)

        def _call_gemini():
            return client.models.generate_content(
                model=model_id,
                contents=contents,
                config=gen_config,
            )

        response = _with_retry(_call_gemini)
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, schema_model):
            return parsed
        raw_text = getattr(response, "text", None) or ""
        return _parse_pydantic(raw_text, schema_model)

    if provider == "openai":
        client = _openai_client()
        input_content: list[dict[str, Any]] = []
        for h in pdfs:
            file_part: dict[str, Any] = {
                "type": "input_file",
                "file_id": h.ref,
            }
            if cfg["pdf_detail"] in ("auto", "low", "high"):
                file_part["detail"] = cfg["pdf_detail"]
            input_content.append(file_part)

        input_content.append({"type": "input_text", "text": prompt})

        strict_schema = _make_openai_strict_schema(schema_model.model_json_schema())
        text_config: dict[str, Any] = {
            "format": {
                "type": "json_schema",
                "name": schema_model.__name__,
                "strict": True,
                "schema": strict_schema,
            },
        }
        if spec["supports_verbosity"] and cfg["verbosity"]:
            text_config["verbosity"] = cfg["verbosity"]

        def _call_openai():
            return client.responses.create(
                model=model_id,
                reasoning={"effort": cfg["thinking_level"]},
                text=text_config,
                input=[{"role": "user", "content": input_content}],
            )

        response = _with_retry(_call_openai)
        raw_text = getattr(response, "output_text", None) or ""
        return _parse_pydantic(raw_text, schema_model)

    raise ValueError(f"Unsupported provider: {provider}")
