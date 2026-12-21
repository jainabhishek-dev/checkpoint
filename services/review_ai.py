"""Full-PDF AI functions for the Document Review workflow.

Sends the entire PDF directly to Gemini or OpenAI (no page-by-page JPEG
splitting) and returns strictly structured findings for tabular display.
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
Review the ENTIRE attached PDF document against ONLY these checkpoints:

{rules}

INSTRUCTIONS:
- Examine every page of the PDF carefully (text, math, tables, diagrams, captions, and layout).
- For each checkpoint, flag EVERY violation you find across the entire document.
- Use the exact checkpoint_id shown in brackets for each checkpoint.
- Set page_num to the 1-based page number where the issue appears (or null if it applies across the whole document).
- Set location to "Page <N>" (e.g. "Page 4") or "Document".
- Quote exact text from the document (20–80 characters). For visual/layout issues, quote the nearest caption, heading, or label.
- Keep issue and suggestion clear and concise (20 words or fewer each).
- Order findings by page_num ascending (document-wide issues last).
- Return an empty findings list if no violations are found.\
"""

_DOUBLE_CHECK_PROMPT_TEMPLATE = """\
A first-pass reviewer flagged the following potential errors in the attached PDF document. Examine the document carefully and independently verify EVERY finding.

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


def build_full_review_prompt(checkpoints: list[dict], persona: str | None = None) -> str:
    """Build the unified Full-PDF review prompt from selected checkpoints + workflow persona."""
    rules = "\n".join(
        f"{i + 1}. [{cp['id']}] ({cp.get('category', 'General')}) {cp['instructions'].strip()}"
        for i, cp in enumerate(checkpoints)
    )
    body = _FULL_REVIEW_PROMPT_TEMPLATE.replace("{rules}", rules)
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
    page_range: tuple[int, int, int] | None = None,
) -> list[dict]:
    """Run a full-PDF (or native multi-page PDF section) review pass and return finding dicts.

    If `page_range` is (start_page, end_page, total_pages), instructs the model
    to report real document page numbers in that range rather than 1..chunk_len.
    """
    if not checkpoints and not custom_prompt:
        return []
    prompt = (
        custom_prompt.strip()
        if (custom_prompt and custom_prompt.strip())
        else build_full_review_prompt(checkpoints, persona=persona)
    )
    if page_range:
        start_pg, end_pg, total_pg = page_range
        prompt = (
            f"PAGE RANGE CONTEXT: This attached PDF is a section containing pages {start_pg} to {end_pg} "
            f"of a {total_pg}-page document (where page 1 of this attachment corresponds to page {start_pg} "
            f"of the full document). Always report the REAL document page number ({start_pg}–{end_pg}) "
            f"in both `page_num` and `location`.\n\n{prompt}"
        )
    result = generate_structured(
        prompt=prompt,
        schema_model=ReviewFindingsResponse,
        settings=settings,
        pdf_handles=[pdf_handle],
    )
    return [item.model_dump() for item in result.findings]


def run_full_pdf_double_check(
    pdf_handle: UploadedPDF,
    findings: list[dict],
    settings: dict[str, Any],
    persona: str | None = None,
) -> list[dict]:
    """Optional Pass 2 verification against the same uploaded PDF handle."""
    if not findings:
        return []
    prompt = build_double_check_prompt(findings, persona=persona)
    result = generate_structured(
        prompt=prompt,
        schema_model=ReviewVerdictsResponse,
        settings=settings,
        pdf_handles=[pdf_handle],
    )
    return [item.model_dump() for item in result.reviews]
