"""Text cleaning for clinical notes."""

import re
from typing import Optional


def clean_note_text(text: str, max_chars: Optional[int] = None) -> str:
    """
    Clean free-text clinical note for modeling.
    - Normalize whitespace and common artifacts
    - Optionally truncate by character count
    """
    if not text or not isinstance(text, str):
        return ""
    # Collapse whitespace
    t = re.sub(r"\s+", " ", text.strip())
    # Remove excessive newlines represented as literal \n
    t = t.replace("\\n", " ")
    t = re.sub(r"\s+", " ", t)
    if max_chars and len(t) > max_chars:
        t = t[:max_chars].rsplit(" ", 1)[0] if " " in t[:max_chars] else t[:max_chars]
    return t.strip()
