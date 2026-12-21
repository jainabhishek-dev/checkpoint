"""AI-powered checkpoint generation for new workflows (supports Gemini & OpenAI)."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

from services.ai_client import generate_structured


class GeneratedCheckpoint(BaseModel):
    category: str
    instructions: str
    type: Literal["rule", "judgment"]
    scope: Literal["page", "document"]


class WorkflowGenerationResponse(BaseModel):
    checkpoints: list[GeneratedCheckpoint] = Field(default_factory=list)


_GENERATION_PROMPT_TEMPLATE = """\
You are designing a document review workflow for CheckPoint, an AI tool that \
reviews full PDF documents against structured checkpoints.

Workflow name: {name}
Checkpoint generation notes: {description}

Generate a thorough, specific set of checkpoints for this workflow.

Checkpoints must be concrete and verifiable against a document PDF.
Good: "Check that all exercise numbers are sequential and flag any gaps or repeats"
Bad: "Check for errors" or "Review the content"\
"""


def generate_workflow_content(
    name: str,
    ai_notes: str,
    settings: dict[str, Any] | None = None,
) -> dict:
    prompt = _GENERATION_PROMPT_TEMPLATE.format(name=name, description=ai_notes)
    res = generate_structured(
        prompt=prompt,
        schema_model=WorkflowGenerationResponse,
        settings=settings or {},
        pdf_handles=None,
    )
    return {"checkpoints": [cp.model_dump() for cp in res.checkpoints]}
