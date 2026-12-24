"""High-level remember, retrieve, view, forget, and clear operations."""

import re

from sentinel_ai.memory.memory_retriever import retrieve_relevant
from sentinel_ai.memory.memory_store import MEMORY_CATEGORIES, MemoryStore, contains_prompt_injection
from sentinel_ai.security.input_validator import prompt_injection_reason


class MemoryManager:
    def __init__(self, store: MemoryStore):
        self.store = store

    @staticmethod
    def category_for(content: str) -> str:
        text = content.casefold()
        if any(word in text for word in ("prefer", "preference", "i like", "i enjoy")):
            return "user_preferences"
        if any(word in text for word in ("project", "sentinel", "repository", "codebase")):
            return "project_information"
        if any(word in text for word in ("task", "todo", "to-do", "working on")):
            return "previous_tasks"
        if any(word in text for word in ("important", "fact", "remember that")):
            return "important_facts"
        return "general_context"

    def remember(self, content: str, category: str | None = None) -> dict[str, str]:
        cleaned = content.strip() if isinstance(content, str) else ""
        if prompt_injection_reason(cleaned):
            raise ValueError("Instruction-like content cannot be saved as memory.")
        selected_category = category or self.category_for(cleaned)
        if not isinstance(selected_category, str) or selected_category not in MEMORY_CATEGORIES:
            raise ValueError("Unknown memory category.")
        saved = self.store.add_memory(cleaned, selected_category)
        conflicts = []
        # Preferences with the same subject are retained side by side and flagged for review.
        if selected_category == "user_preferences" and re.search(r"\b(?:prefer|like|enjoy|dislike|avoid)\b", cleaned, re.I):
            for existing in self.store.list_memories(selected_category):
                if existing["id"] == saved["id"]:
                    continue
                if existing["content"].casefold() != cleaned.casefold() and self._preference_subject(existing["content"]) == self._preference_subject(cleaned):
                    conflict_id = self.store.add_memory_conflict(existing["id"], saved["id"])
                    conflicts.append({"conflict_id": conflict_id, "existing_memory_id": existing["id"], "proposed_memory_id": saved["id"]})
        if conflicts:
            saved["conflicts"] = conflicts
        return saved

    @staticmethod
    def _preference_subject(content: str) -> str:
        text = " ".join(content.casefold().split())
        match = re.search(r"\b(?:prefer|like|enjoy|dislike|avoid)\b", text)
        return text[:match.start()].strip() if match else text

    def update(self, memory_id: str, content: str, *, confirmed: bool = False, confidence: float = 1.0):
        cleaned = content.strip() if isinstance(content, str) else ""
        if prompt_injection_reason(cleaned):
            raise ValueError("Instruction-like content cannot be saved as memory.")
        return self.store.update_memory(memory_id, cleaned, confirm_conflict=confirmed, confidence=confidence)

    def remember_temporarily(self, content: str, category: str | None = None, *, ttl_days: int = 7) -> dict:
        cleaned = content.strip() if isinstance(content, str) else ""
        if prompt_injection_reason(cleaned):
            raise ValueError("Instruction-like content cannot be saved as memory.")
        selected = category or self.category_for(cleaned)
        return self.store.add_memory(cleaned, selected, memory_type="temporary", confidence=0.7, confirmed=False, ttl_days=ttl_days)

    def retrieve(self, query: str, limit: int = 5) -> list[dict[str, str]]:
        if not isinstance(query, str) or not query.strip() or not isinstance(limit, int) or limit < 0:
            raise ValueError("A non-empty memory query and a valid result limit are required.")
        safe_memories = [memory for memory in self.store.list_memories() if not contains_prompt_injection(memory.get("content", ""))]
        return retrieve_relevant(safe_memories, query, limit)

    def view(self) -> dict[str, list[dict[str, str]]]:
        grouped = {category: [] for category in sorted(MEMORY_CATEGORIES)}
        for memory in self.store.list_memories():
            grouped[memory["category"]].append(memory)
        return {category: entries for category, entries in grouped.items() if entries}

    def conflicts(self) -> list[dict]:
        return self.store.pending_memory_conflicts()

    def forget(self, query: str) -> list[dict[str, str]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Provide the memory text to forget.")
        candidates = self.retrieve(query, limit=10)
        normalized = " ".join(query.casefold().split())
        matching = [memory for memory in candidates if normalized in " ".join(memory["content"].casefold().split())]
        if not matching and len(candidates) == 1:
            matching = candidates
        self.store.delete_memories([memory["id"] for memory in matching])
        return matching

    def clear_all(self, confirm: bool = False) -> int:
        return self.store.clear_memories(confirm=confirm)
