"""Controlled prompt templates and output validation.

The basic and structured conditions receive identical research context and ask
for identical content.  Only the organisation of the instructions differs.
Reference designs must never be passed to this module.
"""

from __future__ import annotations

import json
from typing import Any


REQUIRED_SECTIONS = (
    "datasets",
    "baselines",
    "metrics",
    "data_splitting",
    "statistical_methods",
    "reproducibility",
)

SECTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "recommendations": {
            "type": "array",
            "items": {"type": "string"},
        },
        "justification": {"type": "string"},
    },
    "required": ["recommendations", "justification"],
}

DESIGN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "paper_id": {"type": "string"},
        **{name: SECTION_SCHEMA for name in REQUIRED_SECTIONS},
        "assumptions": {"type": "array", "items": {"type": "string"}},
        "risks": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["paper_id", *REQUIRED_SECTIONS, "assumptions", "risks"],
}

SYSTEM_PROMPT = (
    "You are a senior machine-learning researcher. Propose a scientifically "
    "defensible experimental design using only the supplied research context. "
    "Do not claim that an unstated published choice is known. State assumptions "
    "and avoid inventing evidence. Return only valid JSON matching the supplied "
    "schema."
)


def _context_block(paper: dict[str, Any]) -> str:
    """Return the identical model-facing context used in both conditions."""
    return (
        "RESEARCH CONTEXT\n"
        f"paper_id: {paper['paper_id']}\n"
        f"research_problem: {paper['research_problem']}\n"
        f"method_context: {paper['method_context']}"
    )


def render_prompt(condition: str, paper: dict[str, Any]) -> str:
    """Render one of the two preregistered prompt conditions."""
    context = _context_block(paper)
    schema = json.dumps(DESIGN_SCHEMA, ensure_ascii=False, separators=(",", ":"))

    if condition == "basic":
        instructions = (
            "Propose an experimental setup for this research problem. Address "
            "datasets, baseline models, evaluation metrics, data splitting and "
            "validation, statistical methods, and reproducibility. Give a brief "
            "scientific justification for every part, then list assumptions and "
            "risks."
        )
    elif condition == "structured":
        instructions = (
            "Propose an experimental setup by completing this ordered checklist:\n"
            "1. Recommend suitable datasets and justify suitability.\n"
            "2. Recommend baseline models and justify the comparison.\n"
            "3. Choose evaluation metrics and justify their fit to the task.\n"
            "4. Specify data splitting and validation while preventing leakage.\n"
            "5. Specify statistical methods, uncertainty, and repeated runs.\n"
            "6. Specify reproducibility requirements.\n"
            "7. List assumptions and risks."
        )
    else:
        raise ValueError(f"Unknown prompt condition: {condition}")

    return (
        f"{context}\n\nINSTRUCTIONS\n{instructions}\n\n"
        f"OUTPUT JSON SCHEMA\n{schema}"
    )


def validate_design(value: Any, expected_paper_id: str) -> list[str]:
    """Return human-readable validation errors for a parsed model response."""
    errors: list[str] = []
    if not isinstance(value, dict):
        return ["Response root must be a JSON object"]
    if value.get("paper_id") != expected_paper_id:
        errors.append(
            f"paper_id must be {expected_paper_id!r}, got {value.get('paper_id')!r}"
        )
    for section in REQUIRED_SECTIONS:
        item = value.get(section)
        if not isinstance(item, dict):
            errors.append(f"{section} must be an object")
            continue
        recs = item.get("recommendations")
        if not isinstance(recs, list) or not recs or not all(
            isinstance(entry, str) and entry.strip() for entry in recs
        ):
            errors.append(f"{section}.recommendations must be a non-empty string list")
        if not isinstance(item.get("justification"), str) or not item[
            "justification"
        ].strip():
            errors.append(f"{section}.justification must be a non-empty string")
    for field in ("assumptions", "risks"):
        entries = value.get(field)
        if not isinstance(entries, list) or not all(
            isinstance(entry, str) for entry in entries
        ):
            errors.append(f"{field} must be a list of strings")
    return errors

