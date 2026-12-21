"""Full-PDF AI functions for the Document Review workflow.

Sends the COMPLETE PDF directly to Gemini or OpenAI (no page-by-page JPEG
splitting and no PDF slicing) and evaluates one selected checkpoint category
at a time (covering both page-level and document-level checkpoints together).
"""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

from services.ai_client import UploadedPDF, generate_structured


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class ReviewFindingItem(BaseModel):
    page_num: int | None = Field(
        default=None,
        description="1-based page number where the issue occurs, or null if document-wide.",
    )
    checkpoint_id: str = Field(description="Checkpoint ID from the bracketed list, e.g. cp_001.")
    quote: str = Field(description="Exact quoted text (20-80 chars), or nearest caption/label for visual issues.")
    location: str = Field(description="Short location label, e.g. 'Page 3' or 'Document'.")
    issue: str = Field(description="Concise explanation of the violation (<= 20 words).")
    suggestion: str = Field(description="Concise actionable fix (<= 20 words).")


class ReviewFindingsResponse(BaseModel):
    findings: list[ReviewFindingItem] = Field(default_factory=list)


class ReviewVerdictItem(BaseModel):
    finding_id: int
    verdict: Literal["valid", "invalid"]
    reason: str = Field(description="Brief justification (<= 15 words).")


class ReviewVerdictsResponse(BaseModel):
    reviews: list[ReviewVerdictItem] = Field(default_factory=list)


# ── Prompt templates (no hardcoded org/persona — supplied per workflow) ───────

_FULL_REVIEW_PROMPT_TEMPLATE = """\
Review the ENTIRE attached PDF document{category_clause} against ONLY these checkpoints:

{rules}

INSTRUCTIONS:
- Examine the entire PDF carefully from cover to cover (text, math, tables, diagrams, captions, structure, and cross-page consistency).
- Evaluate EVERY checkpoint listed above (both page-specific and whole-document checks).
- Flag EVERY violation you find across the complete document.
- Use the exact checkpoint_id shown in brackets for each checkpoint.
- Set page_num to the 1-based page number where the issue appears (or null if it applies across the whole document).
- Set location to "Page <N>" (e.g. "Page 4") or "Document".
- Quote exact text from the document (20–80 characters). For visual/layout issues, quote the nearest caption, heading, or label.
- Keep issue and suggestion clear and concise (20 words or fewer each).
- Order findings by page_num ascending (document-wide issues last).
- Return an empty findings list if no violations are found.\
"""

_DOUBLE_CHECK_PROMPT_TEMPLATE = """\
A first-pass reviewer flagged the following potential errors in the attached PDF document. Examine the complete document carefully and independently verify EVERY finding.

Findings to verify:
{findings_list}

For each finding:
- Return verdict "valid" ONLY if the quoted text/element actually appears in the document AND the described issue genuinely violates the rule.
- Return verdict "invalid" if the quote cannot be found, was misread, or the issue is incorrect, nitpicky, or exaggerated.
- Include every finding_id from the list above. Keep reason to 15 words or fewer.\
"""


def _with_persona(prompt: str, persona: str | None) -> str:
    cleaned = (persona or "").strip()
    return f"{cleaned}\n\n{prompt}" if cleaned else prompt


def build_full_review_prompt(
    checkpoints: list[dict],
    persona: str | None = None,
    category_name: str | None = None,
) -> str:
    """Build a focused Full-PDF review prompt for a single checkpoint category."""
    rules = "\n".join(
        f"{i + 1}. [{cp['id']}] ({cp.get('category', 'General')}) {cp['instructions'].strip()}"
        for i, cp in enumerate(checkpoints)
    )
    category_clause = f' for "{category_name}"' if category_name else ""
    body = (
        _FULL_REVIEW_PROMPT_TEMPLATE
        .replace("{category_clause}", category_clause)
        .replace("{rules}", rules)
    )
    return _with_persona(body, persona)


def build_double_check_prompt(findings: list[dict], persona: str | None = None) -> str:
    lines = [
        f'{i + 1}. [finding_id: {f["id"]}] ({f.get("location") or "Document"}) '
        f'[{f.get("checkpoint_id", "")}] Quote: "{f.get("quote", "")}" | Issue: {f.get("issue", "")}'
        for i, f in enumerate(findings)
    ]
    body = _DOUBLE_CHECK_PROMPT_TEMPLATE.replace("{findings_list}", "\n".join(lines))
    return _with_persona(body, persona)


# ── Public AI calls ───────────────────────────────────────────────────────────

def run_full_pdf_check(
    pdf_handle: UploadedPDF,
    checkpoints: list[dict],
    settings: dict[str, Any],
    custom_prompt: str | None = None,
    persona: str | None = None,
    category_name: str | None = None,
    cached_content: str | None = None,
) -> list[dict]:
    """Run a complete Full-PDF review pass for one checkpoint category."""
    if not checkpoints and not custom_prompt:
        return []
    prompt = (
        custom_prompt.strip()
        if (custom_prompt and custom_prompt.strip())
        else build_full_review_prompt(checkpoints, persona=persona, category_name=category_name)
    )
    result = generate_structured(
        prompt=prompt,
        schema_model=ReviewFindingsResponse,
        settings=settings,
        pdf_handles=[pdf_handle],
        cached_content=cached_content,
    )
    return [item.model_dump() for item in result.findings]


def run_full_pdf_double_check(
    pdf_handle: UploadedPDF,
    findings: list[dict],
    settings: dict[str, Any],
    persona: str | None = None,
    cached_content: str | None = None,
) -> list[dict]:
    """Optional Pass 2 verification against the same complete uploaded PDF."""
    if not findings:
        return []
    prompt = build_double_check_prompt(findings, persona=persona)
    result = generate_structured(
        prompt=prompt,
        schema_model=ReviewVerdictsResponse,
        settings=settings,
        pdf_handles=[pdf_handle],
        cached_content=cached_content,
    )
    return [item.model_dump() for item in result.reviews]
