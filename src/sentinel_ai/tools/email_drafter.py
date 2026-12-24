"""Generate email drafts without sending or connecting to an email account."""

from typing import Any

from sentinel_ai.llm_config import invoke_gemini


def draft_email(instructions: str, subject: str = "") -> dict[str, str]:
    """Use the existing Gemini integration to return a subject and email body draft."""
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("Provide instructions for the email draft.")
    subject_hint = subject.strip() if isinstance(subject, str) else ""
    prompt = (
        "Write an email draft only. Do not send it or claim that it was sent. "
        "Do not invent recipient names, email addresses, personal details, dates, or facts. "
        "If no recipient name was provided, use a neutral greeting. "
        "Return a useful subject line followed by the email body.\n"
        f"Subject guidance: {subject_hint or '(choose an appropriate subject)'}\n"
        f"Draft instructions: {instructions.strip()}"
    )
    response: Any = invoke_gemini(prompt)
    content = getattr(response, "content", response)
    if isinstance(content, list):
        content = "\n".join(
            part if isinstance(part, str) else part.get("text", "")
            for part in content
            if isinstance(part, str) or (isinstance(part, dict) and part.get("type") == "text")
        )
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("Gemini returned an empty email draft.")
    text = content.strip()
    first_line, separator, remainder = text.partition("\n")
    if first_line.lower().startswith("subject:") and separator:
        return {"subject": first_line.split(":", 1)[1].strip(), "body": remainder.strip()}
    return {"subject": subject_hint or "Email draft", "body": text}
