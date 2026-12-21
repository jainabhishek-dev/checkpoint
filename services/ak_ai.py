"""Full-PDF AI functions for the AK (Answer Key) Review workflow.

Uploads the Chapter PDF and Answer Key PDF ONCE via the active provider's
Files API and reuses those handles across exercise listing, question
extraction, and per-exercise answer verification — eliminating 25-40x
redundant base64 PDF uploads per run.
"""

from __future__ import annotations

import json
from typing import Any, Literal
from pydantic import BaseModel, Field

from services.ai_client import UploadedPDF, generate_structured


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class ExerciseListResponse(BaseModel):
    exercises: list[str] = Field(default_factory=list)


class QuestionStub(BaseModel):
    page_no: int | None = None
    exercise_no: str
    question_no: str


class QuestionListResponse(BaseModel):
    questions: list[QuestionStub] = Field(default_factory=list)


class AkQuestionVerdict(BaseModel):
    page_no: int | None = None
    exercise_no: str
    question_no: str
    present_in_ak: Literal["Yes", "No"]
    answer_correct: Literal["Yes", "No", "Manual Review Required"]
    suggestions: str | None = None


class AkReviewResponse(BaseModel):
    results: list[AkQuestionVerdict] = Field(default_factory=list)


# ── Default prompt ─────────────────────────────────────────────────────────────

AK_REVIEW_DEFAULT_PROMPT = """\
You are an expert Mathematics Educator and Answer Key Reviewer.

Your task is to review the Answer Key against the Chapter PDF and identify any missing or incorrect answers.

Column Rules:

Present in AK?
Use: Yes / No

Answer Correct?
Use: Yes / No / Manual Review Required

Use "Manual Review Required" only when:
- The answer depends on a diagram, graph, table, construction, or image that cannot be interpreted reliably.
- The question is unclear due to scan quality or missing information.
- The question requires visual verification that cannot be performed confidently.

Suggestions:
- If Present in AK = No: Mention "Answer missing in AK." Provide the correct answer wherever possible.
- If Answer Correct? = No: Provide the correct answer.
- If Answer Correct? = Manual Review Required: Clearly explain the issue requiring manual verification.
Keep suggestions concise and correction-focused.

Mathematics Accuracy Rules:

Numerical Answers:
- Recalculate the answer independently.
- Check all arithmetic operations carefully.
- Verify signs (+, -), decimal placement, and place value.
- Verify rounding and estimation requirements wherever applicable.
- Check units and unit conversions.
- Ensure the final answer matches the form requested in the question.

Fractions and Decimals:
- Verify calculations independently.
- Ensure fractions are simplified when required.
- Accept equivalent fractions unless the question explicitly requires simplest form.
- Verify conversion between fractions, decimals, and percentages.

Algebra:
- Substitute values back into the original equation whenever possible.
- Check that all solutions satisfy the given conditions.
- Verify expansion, factorisation, simplification, and algebraic manipulation.
- Check for extraneous solutions.

Geometry and Mensuration:
- Verify formulas used.
- Recalculate measurements independently.
- Check units carefully.
- Verify that the answer corresponds to the quantity asked.
- Verify geometric properties, angle measures, and constructions wherever possible.

Data Handling and Statistics:
- Recalculate totals, averages, percentages, ratios, mean, median, and mode wherever applicable.
- Verify interpretation of tables, graphs, pictographs, and charts.
- Ensure scales and labels have been interpreted correctly.

Graphs, Tables, and Diagrams:
- Do not mark an answer correct solely because it appears visually similar.
- Verify values, labels, scales, coordinates, plotted points, and data representation.
- If the graphical answer cannot be reliably verified, mark as "Manual Review Required".

Word Problems:
- Independently solve the complete problem.
- Verify that the final answer addresses the actual question asked.
- Check units and context.
- Ensure intermediate calculation errors have not resulted in an incorrect final answer.

Multiple-Part Questions:
- Verify every subpart independently.
- Mark the answer incorrect if any required subpart is missing or incorrect.
- Clearly identify the incorrect subpart.

Matching, Fill in the Blanks, True/False, and MCQs:
- Independently verify each item.
- Do not assume the provided answer is correct.
- Check all options before validating an MCQ answer.

Answer Format Validation:
Treat answer-format errors as incorrect when the question explicitly requires a specific format, such as:
- Fraction instead of decimal
- Simplest form
- Ascending order / Descending order
- Units
- Labelled diagram or graph
- Table format
- Specific notation requested in the question

Final Validation Rule:
Never mark an answer as correct unless it has been independently verified mathematically.
If there is uncertainty, use "Manual Review Required" rather than guessing.

Important Instructions:
- Do not skip any exercise question.
- Do not stop after finding an error.
- Solve questions independently before comparing with the Answer Key.
- If a question is missing from the Answer Key, still solve it and provide the correct answer.
- Be especially careful with signs, units, decimal values, fractions, place value, ordering, graphs, tables, and geometry-related answers.
- Treat every subpart as a separate answer-checking unit.\
"""

_EXERCISE_LIST_PROMPT = """\
You are reading a Mathematics chapter PDF.

List the names of ALL exercises in this chapter (e.g. "Exercise 5A", "Exercise 5B", etc.).
Include every exercise that contains questions students must answer.

DO NOT include: Solved Examples, Activities, Projects, Fun Facts, Think and Discuss, Warm-up sections.

Important: If the chapter has an "Additional Exercise" section that contains labeled sub-sections
(e.g. "A. Solve", "B. Application Based Questions", "C. Higher Order Thinking Skills",
"D. Case Based Questions", "E. Assertion-Reason Based Questions"), list EACH sub-section
as a separate entry: "Additional Exercise A", "Additional Exercise B", etc.
Do NOT return a single "Additional Exercise" entry if sub-sections exist.\
"""

_BATCH_EXTRACTION_PROMPT_TEMPLATE = """\
You are reading a Mathematics chapter PDF.

Extract ALL questions ONLY from this specific exercise: "{exercise_name}"

Rules:
- Treat every subpart independently (e.g. 1, 2(a), 2(b), 3(c)(i)).
- Do NOT extract questions from Solved Examples, Activities, or any other non-exercise content.
- Include every question and every subpart from "{exercise_name}" — do not stop early.
- Set page_no to the 1-based page number where each question appears, and exercise_no to "{exercise_name}".\
"""

_EXERCISE_VERIFICATION_PROMPT_TEMPLATE = """\
You are verifying that all questions from a specific exercise in the attached chapter PDF have been captured.

Exercise to verify: {exercise_no}

Questions already found:
{found_json}

Scan the chapter PDF carefully for {exercise_no} and return ONLY questions that were MISSED (not already in the list above).
Return an empty questions list if nothing is missing.\
"""

_EXERCISE_REVIEW_PROMPT_TEMPLATE = """\
DOCUMENT 1 (first attachment): The CHAPTER PDF (contains the questions).
DOCUMENT 2 (second attachment): The ANSWER KEY PDF (contains the answers to check).

Exercise to review: {exercise_no}

Questions from this exercise to review:
{questions_json}

For each question above:
1. Locate the question in DOCUMENT 1 (Chapter PDF).
2. Locate the corresponding answer in DOCUMENT 2 (Answer Key PDF).
3. Independently solve the question step by step.
4. Return present_in_ak, answer_correct, and suggestions.

--- Review Instructions ---
{review_prompt}
--- End of Review Instructions ---

Return one object per question in the exact same order as the input list.\
"""


# ── Public AI calls ───────────────────────────────────────────────────────────

def list_exercises(chapter_pdf: UploadedPDF, settings: dict[str, Any]) -> list[str]:
    res = generate_structured(
        prompt=_EXERCISE_LIST_PROMPT,
        schema_model=ExerciseListResponse,
        settings=settings,
        pdf_handles=[chapter_pdf],
    )
    return [name.strip() for name in res.exercises if name and name.strip()]


def extract_exercise_questions(
    chapter_pdf: UploadedPDF,
    exercise_name: str,
    settings: dict[str, Any],
) -> list[dict]:
    prompt = _BATCH_EXTRACTION_PROMPT_TEMPLATE.replace("{exercise_name}", exercise_name)
    res = generate_structured(
        prompt=prompt,
        schema_model=QuestionListResponse,
        settings=settings,
        pdf_handles=[chapter_pdf],
    )
    return [q.model_dump() for q in res.questions]


def verify_exercise_questions(
    chapter_pdf: UploadedPDF,
    exercise_no: str,
    found_questions: list[dict],
    settings: dict[str, Any],
) -> list[dict]:
    prompt = (
        _EXERCISE_VERIFICATION_PROMPT_TEMPLATE
        .replace("{exercise_no}", exercise_no)
        .replace("{found_json}", json.dumps(found_questions, indent=2))
    )
    res = generate_structured(
        prompt=prompt,
        schema_model=QuestionListResponse,
        settings=settings,
        pdf_handles=[chapter_pdf],
    )
    return [q.model_dump() for q in res.questions]


def review_ak_exercise(
    chapter_pdf: UploadedPDF,
    ak_pdf: UploadedPDF,
    exercise_no: str,
    questions: list[dict],
    review_prompt: str,
    settings: dict[str, Any],
) -> list[dict]:
    if not questions:
        return []
    prompt = (
        _EXERCISE_REVIEW_PROMPT_TEMPLATE
        .replace("{exercise_no}", exercise_no)
        .replace("{questions_json}", json.dumps(questions, indent=2))
        .replace("{review_prompt}", review_prompt)
    )
    res = generate_structured(
        prompt=prompt,
        schema_model=AkReviewResponse,
        settings=settings,
        pdf_handles=[chapter_pdf, ak_pdf],
    )
    return [r.model_dump() for r in res.results]
