"""Model catalog and per-model customizable parameter definitions.

Defines the supported Google Gemini and OpenAI ChatGPT models, their exact
API model IDs, and the exact valid options for each customizable setting so
the Settings UI and AI client never send unsupported parameters.
"""

from __future__ import annotations

import os
from typing import Any

MODELS: list[dict[str, Any]] = [
    {
        "id": "gemini-helium",
        "label": "Gemini Helium",
        "provider": "gemini",
        "description": "Fast, cost-efficient Gemini model with flexible thinking from minimal to extra high.",
        "thinking_label": "Thinking Level",
        "thinking_levels": ["minimal", "low", "medium", "high", "xhigh"],
        "default_thinking": "medium",
        "pdf_detail_label": "PDF Detail",
        "pdf_details": ["low", "medium", "high"],
        "default_pdf_detail": "medium",
        "supports_verbosity": False,
        "verbosity_levels": [],
        "default_verbosity": "medium",
    },
    {
        "id": "gemini-4-hydrogen",
        "label": "Gemini 4 Hydrogen",
        "provider": "gemini",
        "description": "Balanced Gemini 4 model for structured document analysis and everyday reviews.",
        "thinking_label": "Thinking Level",
        "thinking_levels": ["low", "medium", "high", "xhigh"],
        "default_thinking": "high",
        "pdf_detail_label": "PDF Detail",
        "pdf_details": ["low", "medium", "high"],
        "default_pdf_detail": "medium",
        "supports_verbosity": False,
        "verbosity_levels": [],
        "default_verbosity": "medium",
    },
    {
        "id": "gemini-4-neon",
        "label": "Gemini 4 Neon",
        "provider": "gemini",
        "description": "High-reasoning Gemini 4 model for complex math, dense textbooks, and deep QA.",
        "thinking_label": "Thinking Level",
        "thinking_levels": ["low", "medium", "high", "xhigh"],
        "default_thinking": "high",
        "pdf_detail_label": "PDF Detail",
        "pdf_details": ["low", "medium", "high"],
        "default_pdf_detail": "high",
        "supports_verbosity": False,
        "verbosity_levels": [],
        "default_verbosity": "medium",
    },
    {
        "id": "gpt-6.2-sol",
        "label": "GPT-6.2 Sol",
        "provider": "openai",
        "description": "Balanced OpenAI model combining strong reasoning with everyday efficiency.",
        "thinking_label": "Reasoning Effort",
        "thinking_levels": ["low", "medium", "high", "xhigh"],
        "default_thinking": "medium",
        "pdf_detail_label": "PDF Detail",
        "pdf_details": ["auto", "low", "high"],
        "default_pdf_detail": "auto",
        "supports_verbosity": True,
        "verbosity_levels": ["low", "medium", "high"],
        "default_verbosity": "medium",
    },
    {
        "id": "gpt-6.3-astra",
        "label": "GPT-6.3 Astra",
        "provider": "openai",
        "description": "Flagship OpenAI reasoning model for deep math verification and thorough document audits.",
        "thinking_label": "Reasoning Effort",
        "thinking_levels": ["low", "medium", "high", "xhigh", "max"],
        "default_thinking": "high",
        "pdf_detail_label": "PDF Detail",
        "pdf_details": ["auto", "low", "high"],
        "default_pdf_detail": "auto",
        "supports_verbosity": True,
        "verbosity_levels": ["low", "medium", "high"],
        "default_verbosity": "medium",
    },
]

MODEL_MAP: dict[str, dict[str, Any]] = {m["id"]: m for m in MODELS}

DEFAULT_MODEL_ID = "gemini-helium"


def get_model_spec(model_id: str | None) -> dict[str, Any]:
    if model_id and model_id in MODEL_MAP:
        return MODEL_MAP[model_id]
    return MODEL_MAP[DEFAULT_MODEL_ID]


def default_settings() -> dict[str, Any]:
    spec = MODEL_MAP[DEFAULT_MODEL_ID]
    return {
        "model_id": spec["id"],
        "thinking_level": spec["default_thinking"],
        "pdf_detail": spec["default_pdf_detail"],
        "verbosity": spec["default_verbosity"],
        "enable_double_check": True,
    }


def normalize_settings(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and clamp user settings against the chosen model's supported values."""
    base = default_settings()
    if not raw:
        return base

    spec = get_model_spec(raw.get("model_id"))
    thinking = raw.get("thinking_level")
    if thinking not in spec["thinking_levels"]:
        thinking = spec["default_thinking"]

    pdf_detail = raw.get("pdf_detail")
    if pdf_detail not in spec["pdf_details"]:
        pdf_detail = spec["default_pdf_detail"]

    verbosity = raw.get("verbosity")
    if spec["supports_verbosity"]:
        if verbosity not in spec["verbosity_levels"]:
            verbosity = spec["default_verbosity"]
    else:
        verbosity = spec["default_verbosity"]

    double_check = raw.get("enable_double_check")
    if double_check is None:
        double_check = True

    return {
        "model_id": spec["id"],
        "thinking_level": thinking,
        "pdf_detail": pdf_detail,
        "verbosity": verbosity,
        "enable_double_check": bool(double_check),
    }


def provider_status() -> dict[str, bool]:
    """Purely local env-var check (makes ZERO API calls and uses ZERO tokens)."""
    return {
        "gemini": bool((os.getenv("GEMINI_API_KEY") or "").strip()),
        "openai": bool((os.getenv("OPENAI_API_KEY") or "").strip()),
    }
