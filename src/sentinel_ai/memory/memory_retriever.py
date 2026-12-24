"""Small local lexical retrieval for relevant saved memories."""

import re
from datetime import datetime, timezone
from collections.abc import Iterable

_STOP_WORDS = frozenset({"about", "after", "again", "also", "and", "are", "can", "could", "does", "for", "from", "have", "how", "into", "just", "like", "me", "my", "please", "that", "the", "their", "them", "there", "this", "what", "when", "where", "which", "who", "with", "would", "you", "your"})


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]{2,}", text.casefold()) if token not in _STOP_WORDS}


def retrieve_relevant(memories: Iterable[dict], query: str, limit: int = 5) -> list[dict]:
    """Rank a bounded memory set by query token overlap, with recent items as tie-breakers."""
    query_terms = _tokens(query)
    if not query_terms:
        return []
    ranked = []
    now = datetime.now(timezone.utc)
    for memory in memories:
        terms = _tokens(f"{memory.get('category', '')} {memory.get('content', '')}")
        overlap = len(query_terms & terms)
        if overlap:
            try:
                age_days = max(0.0, (now - datetime.fromisoformat(memory.get("updated_at") or memory.get("created_at", "")).astimezone(timezone.utc)).total_seconds() / 86400)
            except (ValueError, TypeError):
                age_days = 3650.0
            recency = 1.0 / (1.0 + age_days / 90.0)
            confidence = float(memory.get("confidence", 1.0))
            # Relevance dominates, then confidence and recency; scores stay deterministic.
            score = (overlap / max(1, len(query_terms))) * 0.72 + confidence * 0.18 + recency * 0.10
            ranked.append((score, memory.get("updated_at") or memory.get("created_at", ""), memory))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in ranked[:max(0, limit)]]
