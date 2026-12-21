"""Full-PDF AI functions for the CIC (Comment Incorporation Check) workflow.

Compares the complete Original PDF and complete Revised PDF directly (no
page-by-page JPEG splitting), so edits that shift content across pages are
detected cleanly.
"""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

from services.ai_client import UploadedPDF, generate_structured


# ── Pydantic schema ───────────────────────────────────────────────────────────

class CicVerdictItem(BaseModel):
    comment_id: str
    verdict: Literal["fixed", "not_fixed", "not_sure"]
    reason: str = Field(description="Concise explanation (<= 20 words).")
    page_resolved: int | None = Field(
        default=None,
        description="1-based page number in the REVISED document where the fix was verified (or null if unknown).",
    )


class CicVerdictsResponse(BaseModel):
    verdicts: list[CicVerdictItem] = Field(default_factory=list)


# ── Prompt ────────────────────────────────────────────────────────────────────

_CIC_FULL_PDF_PROMPT = """\
You are checking whether reviewer comments from an original PDF have been properly incorporated into a revised PDF.

DOCUMENT 1 (first attachment): The ORIGINAL document (the version reviewers commented on).
DOCUMENT 2 (second attachment): The REVISED document (should have addressed the comments).

Note: Incorporating edits may shift content to nearby pages in DOCUMENT 2. Always check both the original page and surrounding pages (or wherever the section moved) in DOCUMENT 2 before deciding.

Reviewer comments to verify:
{comments_list}

For EVERY comment above, determine whether it has been incorporated in DOCUMENT 2:
- "fixed": The requested change has been clearly incorporated in DOCUMENT 2.
- "not_fixed": The issue pointed out by the comment still remains unaddressed in DOCUMENT 2.
- "not_sure": Cannot determine with confidence even after checking both full documents.

Include EVERY comment_id in your response. Keep reason concise (20 words or fewer) and set page_resolved to the 1-based page number in DOCUMENT 2 where you checked the item.\
"""


def _format_comments(comments: list[dict]) -> str:
    lines = []
    for i, c in enumerate(comments, 1):
        cid = c.get("id", "")
        author = c.get("author", "")
        content = c.get("content", "")
        page_hint = c.get("page_num")
        hint_str = f" (original page {page_hint})" if page_hint else ""
        author_str = f" [{author}]" if author else ""
        lines.append(f'{i}. [comment_id: {cid}]{hint_str}{author_str} "{content}"')
    return "\n".join(lines)


def run_full_cic_check(
    original_pdf: UploadedPDF,
    revised_pdf: UploadedPDF,
    comments: list[dict],
    settings: dict[str, Any],
) -> list[dict]:
    """Evaluate a batch of reviewer comments against both uploaded full PDFs."""
    if not comments:
        return []
    prompt = _CIC_FULL_PDF_PROMPT.replace("{comments_list}", _format_comments(comments))
    result = generate_structured(
        prompt=prompt,
        schema_model=CicVerdictsResponse,
        settings=settings,
        pdf_handles=[original_pdf, revised_pdf],
    )
    return [item.model_dump() for item in result.verdicts]
