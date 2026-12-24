"""Session-scoped conversation persistence with a bounded prompt context window."""

import os

from sentinel_ai.memory.memory_store import MemoryStore


class ConversationManager:
    def __init__(self, store: MemoryStore, context_window: int | None = None):
        self.store = store
        if context_window is None:
            try:
                context_window = int(os.environ.get("SENTINEL_HISTORY_CONTEXT_WINDOW", "10"))
            except ValueError:
                context_window = 10
        if not 1 <= context_window <= 100:
            raise ValueError("History context window must be between 1 and 100 messages.")
        self.context_window = context_window

    def add_user_message(self, conversation_id: str, content: str) -> bool:
        return self.store.save_message(conversation_id, "user", content)

    def add_assistant_message(self, conversation_id: str, content: str) -> bool:
        return self.store.save_message(conversation_id, "assistant", content)

    def recent_context(self, conversation_id: str) -> list[dict[str, str]]:
        return self.store.recent_messages(conversation_id, self.context_window)

    def prompt_context(self, conversation_id: str) -> list[dict[str, str]]:
        """Use a durable extractive summary plus a small recent window for model context."""
        messages = self.store.recent_messages(conversation_id, 100)
        if len(messages) <= self.context_window:
            return messages
        older = messages[:-self.context_window]
        summary = self.store.conversation_summary(conversation_id)
        if not summary or summary["message_count"] < len(older):
            bullets = []
            for item in older:
                text = " ".join(item["content"].split())
                if not text:
                    continue
                # Keep likely decisions and unfinished work first, then useful user facts.
                priority = any(term in text.casefold() for term in ("decided", "will ", "must ", "unfinished", "pending", "next step", "agreed"))
                bullets.append((priority, item["role"], text[:320]))
            bullets.sort(key=lambda row: row[0], reverse=True)
            compact = "\n".join(f"{role}: {text}" for _, role, text in bullets[:10])[:3500]
            self.store.save_conversation_summary(conversation_id, compact, len(older))
            summary = self.store.conversation_summary(conversation_id)
        recent = messages[-self.context_window:]
        if summary and summary.get("summary"):
            return [{"role": "summary", "content": summary["summary"], "created_at": summary["updated_at"]}, *recent]
        return recent
