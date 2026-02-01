"""LLM-based interpretability: summarize why a patient was flagged, extract risk phrases."""

import os
from typing import Optional

from config import EXPLAIN_TOP_K, OPENAI_MODEL


def _truncate_note(text: str, max_chars: int = 3000) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[... truncated ...]"


def explain_risk_with_llm(
    note_snippet: str,
    risk_score: float,
    provider: str = "openai",
    model: Optional[str] = None,
) -> str:
    """
    Use an LLM to generate a clinician-readable explanation of why this patient
    was flagged (for prioritization only — not diagnosis).
    """
    model = model or OPENAI_MODEL
    note_snippet = _truncate_note(note_snippet)
    prompt = f"""You are assisting with clinical decision prioritization. A risk model has flagged an admission with risk score {risk_score:.2f} (0–1). Below is a snippet of the clinical note. Generate a short, clinician-readable summary (2–4 sentences) of potential risk factors or concerning patterns in the note that might justify prioritization for review. Do not diagnose or recommend treatment. Focus on observations that support prioritization.

Note snippet:
{note_snippet}

Summary:"""

    if provider == "openai":
        try:
            from openai import OpenAI
            client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=256,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            return f"[LLM explanation unavailable: {e}]"
    # Placeholder for anthropic / local
    return "[Set LLM_PROVIDER and API key for explanations.]"


def extract_risk_phrases(
    note_snippet: str,
    provider: str = "openai",
    model: Optional[str] = None,
) -> list[str]:
    """
    Use an LLM to extract 3–5 short phrases from the note that might indicate
    elevated risk (for interpretability only).
    """
    model = model or OPENAI_MODEL
    note_snippet = _truncate_note(note_snippet, max_chars=2500)
    prompt = f"""From the following clinical note excerpt, list 3–5 short phrases (each under 15 words) that could be relevant to clinical risk or prioritization. One phrase per line. No diagnosis or treatment — only observable findings or descriptors.

Note:
{note_snippet}

Phrases:"""

    if provider == "openai":
        try:
            from openai import OpenAI
            client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
            )
            text = resp.choices[0].message.content.strip()
            return [line.strip() for line in text.splitlines() if line.strip()][:5]
        except Exception as e:
            return [f"[Extraction unavailable: {e}]"]
    return ["[Set LLM provider and API key for phrase extraction.]"]
