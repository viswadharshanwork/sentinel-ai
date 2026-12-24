"""Optional LangSearch Web Search API integration."""

import json
import os
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv

SEARCH_ENDPOINT = "https://api.langsearch.com/v1/web-search"
SEARCH_TIMEOUT_SECONDS = 30.0


def _search_key() -> str | None:
    """Load the project environment and return the optional LangSearch key."""
    env_path = Path(__file__).resolve().parents[3] / ".env"
    load_dotenv(env_path)
    return os.getenv("LANGSEARCH_API_KEY")


def _unavailable(query: str, message: str) -> dict[str, Any]:
    return {"available": False, "query": query, "results": [], "message": message}


def search_web(query: str, api_key: str | None = None, count: int = 5) -> dict[str, Any]:
    """Search LangSearch and return normalized title, URL, text, and date records."""
    if not isinstance(query, str) or not query.strip():
        return _unavailable("", "Enter a search query.")
    clean_query = query.strip()
    try:
        result_count = max(1, min(50, int(count)))
    except (TypeError, ValueError):
        result_count = 5
    key = api_key or _search_key()
    if not key or not key.strip():
        return _unavailable(
            clean_query,
            "Web search is unavailable because LANGSEARCH_API_KEY is not configured.",
        )

    request = Request(
        SEARCH_ENDPOINT,
        data=json.dumps(
            {"query": clean_query, "count": result_count, "contents": {"text": True}}
        ).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key.strip()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=SEARCH_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        exc.close()
        return _unavailable(clean_query, f"LangSearch returned HTTP {exc.code}.")
    except URLError as exc:
        if isinstance(exc.reason, TimeoutError) or "timeout" in str(exc.reason).lower():
            return _unavailable(clean_query, "LangSearch search request timed out.")
        return _unavailable(clean_query, "LangSearch could not be reached.")
    except (TimeoutError, OSError) as exc:
        if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
            return _unavailable(clean_query, "LangSearch search request timed out.")
        return _unavailable(clean_query, "LangSearch could not be reached.")
    except (UnicodeDecodeError, json.JSONDecodeError):
        return _unavailable(clean_query, "LangSearch returned an invalid JSON response.")

    if not isinstance(payload, dict):
        return _unavailable(clean_query, "LangSearch returned an invalid response shape.")
    if str(payload.get("code", "")) != "200":
        return _unavailable(clean_query, "LangSearch reported an API error.")
    data = payload.get("data")
    pages = data.get("webPages") if isinstance(data, dict) else None
    values = pages.get("value") if isinstance(pages, dict) else None
    if not isinstance(values, list):
        return _unavailable(clean_query, "LangSearch returned an invalid results shape.")

    results = []
    for item in values[:5]:
        if not isinstance(item, dict):
            continue
        text = item.get("text") if isinstance(item.get("text"), str) else ""
        snippet = item.get("snippet") if isinstance(item.get("snippet"), str) else ""
        results.append(
            {
                "title": item.get("name", "") if isinstance(item.get("name", ""), str) else "",
                "url": item.get("url", "") if isinstance(item.get("url", ""), str) else "",
                "snippet": text or snippet,
                "text": text,
                "date_published": item.get("datePublished"),
            }
        )
    message = "" if results else "LangSearch completed the search but returned no results."
    return {"available": True, "query": clean_query, "results": results, "message": message}
