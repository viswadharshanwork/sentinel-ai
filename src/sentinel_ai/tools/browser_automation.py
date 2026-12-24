"""Read-only public webpage retrieval with DNS-pinned, redirect-checked connections."""

from __future__ import annotations

import http.client
import ipaddress
import re
import socket
import ssl
from html.parser import HTMLParser
from typing import Any, Callable
from urllib.parse import urljoin, urlsplit, urlunsplit

from sentinel_ai.security.input_validator import prompt_injection_reason
from sentinel_ai.security.secret_scanner import redact_secrets

NAVIGATION_TIMEOUT_SECONDS = 12.0
MAX_REDIRECTS = 5
MAX_PAGE_BYTES = 2_000_000
MAX_CONTENT_CHARS = 30_000
MAX_LINKS = 50
MAX_PAGES = 5
_REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})


class BrowserAutomationError(ValueError):
    """A browser target or page response is outside supported read-only limits."""


def validate_url_syntax(url: str) -> tuple[str, str, int, str]:
    """Validate URL shape and block local/private literal destinations."""
    if not isinstance(url, str) or not url.strip() or len(url) > 2048 or any(ord(char) < 32 or ord(char) == 127 for char in url):
        raise BrowserAutomationError("Provide a valid public webpage URL.")
    try:
        parsed = urlsplit(url.strip())
        port = parsed.port
    except ValueError:
        raise BrowserAutomationError("The webpage URL is malformed.") from None
    if parsed.scheme.lower() not in {"http", "https"}:
        raise BrowserAutomationError("Only HTTP and HTTPS webpage URLs are supported.")
    if not parsed.hostname or parsed.username is not None or parsed.password is not None:
        raise BrowserAutomationError("Webpage URLs must not contain credentials and must include a hostname.")
    if "\\" in parsed.netloc:
        raise BrowserAutomationError("Backslashes are not allowed in webpage URL hosts.")
    try:
        hostname = parsed.hostname.rstrip(".").encode("idna").decode("ascii").lower()
    except (UnicodeError, ValueError):
        raise BrowserAutomationError("The webpage hostname is malformed.") from None
    if not hostname or hostname == "localhost" or hostname.endswith((".localhost", ".local", ".internal", ".home", ".lan")):
        raise BrowserAutomationError("Local and private network destinations are blocked.")
    try:
        address = ipaddress.ip_address(hostname.split("%", 1)[0])
    except ValueError:
        address = None
    if address is not None and not address.is_global:
        raise BrowserAutomationError("Local and private network destinations are blocked.")
    scheme = parsed.scheme.lower()
    target_port = port or (443 if scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path += "?" + parsed.query
    # Fragments never go to the server.
    return scheme, hostname, target_port, path


def _resolve_public_addresses(hostname: str, port: int) -> list[str]:
    try:
        records = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError:
        raise BrowserAutomationError("The public webpage hostname could not be resolved.") from None
    addresses = list(dict.fromkeys(record[4][0] for record in records))
    if not addresses:
        raise BrowserAutomationError("The public webpage hostname has no usable network address.")
    try:
        if any(not ipaddress.ip_address(value.split("%", 1)[0]).is_global for value in addresses):
            raise BrowserAutomationError("Local and private network destinations are blocked.")
    except ValueError:
        raise BrowserAutomationError("The webpage hostname resolved to an invalid network address.") from None
    return addresses


def _pinned_http_get(url: str, ip_address: str, timeout: float, max_bytes: int) -> tuple[int, dict[str, str], bytes]:
    """Connect to a previously validated IP while preserving the original Host and TLS name."""
    scheme, hostname, port, target = validate_url_syntax(url)
    connection: http.client.HTTPConnection
    raw_socket = socket.create_connection((ip_address, port), timeout=timeout)
    try:
        if scheme == "https":
            context = ssl.create_default_context()
            pinned_socket = context.wrap_socket(raw_socket, server_hostname=hostname)
            connection = http.client.HTTPSConnection(hostname, port=port, timeout=timeout, context=context)
        else:
            pinned_socket = raw_socket
            connection = http.client.HTTPConnection(hostname, port=port, timeout=timeout)
        connection.sock = pinned_socket
        host_header = f"[{hostname}]" if ":" in hostname else hostname
        default_port = 443 if scheme == "https" else 80
        if port != default_port:
            host_header = f"{host_header}:{port}"
        connection.request("GET", target, headers={
            "Host": host_header,
            "User-Agent": "SentinelAI-ReadOnlyResearch/1.0",
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
            "Accept-Encoding": "identity",
            "Connection": "close",
        })
        response = connection.getresponse()
        content_length = response.getheader("Content-Length")
        if content_length:
            try:
                if int(content_length) > max_bytes:
                    raise BrowserAutomationError("The webpage exceeds the supported response size limit.")
            except ValueError:
                raise BrowserAutomationError("The webpage returned an invalid response size.") from None
        body = response.read(max_bytes + 1)
        if len(body) > max_bytes:
            raise BrowserAutomationError("The webpage exceeds the supported response size limit.")
        return response.status, {key.lower(): value for key, value in response.getheaders()}, body
    finally:
        try:
            connection.close()
        except UnboundLocalError:
            raw_socket.close()


class _PageExtractor(HTMLParser):
    """Extract visible-ish text, title, metadata, and anchor links from HTML."""

    _IGNORED = frozenset({"script", "style", "noscript", "svg", "canvas", "template", "head", "nav", "header", "footer", "aside"})

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ""
        self._in_title = False
        self._ignored_depth = 0
        self._text: list[str] = []
        self._meta: list[dict[str, str]] = []
        self._links: list[dict[str, str]] = []
        self._link_href: str | None = None
        self._link_text: list[str] = []

    def handle_starttag(self, tag: str, attrs):
        values = dict(attrs)
        if tag in self._IGNORED:
            self._ignored_depth += 1
        if tag == "title":
            self._in_title = True
        if tag == "meta":
            key = values.get("name") or values.get("property") or values.get("http-equiv")
            content = values.get("content")
            if key and content:
                self._meta.append({"name": key[:100], "content": content[:1000]})
        if tag == "a" and values.get("href"):
            self._link_href = values["href"]
            self._link_text = []

    def handle_endtag(self, tag: str):
        if tag == "title":
            self._in_title = False
        if tag == "a" and self._link_href is not None:
            self._links.append({"href": self._link_href, "text": " ".join("".join(self._link_text).split())[:300]})
            self._link_href = None
            self._link_text = []
        if tag in self._IGNORED and self._ignored_depth:
            self._ignored_depth -= 1

    def handle_data(self, data: str):
        if self._in_title:
            self.title += data
        if not self._ignored_depth and data.strip():
            self._text.append(data.strip())
        if self._link_href is not None:
            self._link_text.append(data)

    def result(self, page_url: str) -> tuple[str, str, list[dict[str, str]], list[dict[str, str]]]:
        content = " ".join(" ".join(self._text).split())[:MAX_CONTENT_CHARS]
        links = []
        seen = set()
        for item in self._links:
            href = item["href"].strip()
            if not href or href.startswith(("#", "mailto:", "tel:", "javascript:", "data:")):
                continue
            absolute = urljoin(page_url, href)
            try:
                parsed = urlsplit(absolute)
                if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
                    continue
                # Remove fragments, and do not expose malformed or local links as research sources.
                validate_url_syntax(absolute)
                absolute = urlunsplit((parsed.scheme.lower(), parsed.netloc, parsed.path or "/", parsed.query, ""))
            except (ValueError, BrowserAutomationError):
                continue
            if absolute not in seen:
                seen.add(absolute)
                links.append({"url": absolute, "text": item["text"]})
            if len(links) >= MAX_LINKS:
                break
        return self.title.strip()[:500], content, links, self._meta[:100]


class BrowserAutomation:
    """Safe, read-only HTML navigation using a public-IP-pinned HTTP transport."""

    def __init__(
        self,
        resolver: Callable[[str, int], list[str]] = _resolve_public_addresses,
        requester: Callable[[str, str, float, int], tuple[int, dict[str, str], bytes]] = _pinned_http_get,
        timeout: float = NAVIGATION_TIMEOUT_SECONDS,
        max_bytes: int = MAX_PAGE_BYTES,
    ):
        self.resolver = resolver
        self.requester = requester
        self.timeout = min(max(float(timeout), 0.1), 30.0)
        self.max_bytes = min(max(int(max_bytes), 1024), MAX_PAGE_BYTES)

    def open_page(self, url: str) -> dict[str, Any]:
        requested_url = url if isinstance(url, str) else ""
        current = requested_url
        try:
            for redirect in range(MAX_REDIRECTS + 1):
                scheme, hostname, port, _target = validate_url_syntax(current)
                addresses = self.resolver(hostname, port)
                if not addresses:
                    raise BrowserAutomationError("The webpage hostname has no usable network address.")
                try:
                    parsed_addresses = [ipaddress.ip_address(value.split("%", 1)[0]) for value in addresses]
                except ValueError:
                    raise BrowserAutomationError("The webpage hostname resolved to an invalid network address.") from None
                if any(not address.is_global for address in parsed_addresses):
                    raise BrowserAutomationError("Local and private network destinations are blocked.")
                status, headers, body = self.requester(current, addresses[0], self.timeout, self.max_bytes)
                if not isinstance(body, bytes) or len(body) > self.max_bytes:
                    raise BrowserAutomationError("The webpage exceeds the supported response size limit.")
                content_length = headers.get("content-length", "")
                if content_length:
                    try:
                        if int(content_length) > self.max_bytes:
                            raise BrowserAutomationError("The webpage exceeds the supported response size limit.")
                    except ValueError:
                        raise BrowserAutomationError("The webpage returned an invalid response size.") from None
                if status in _REDIRECT_CODES:
                    location = headers.get("location")
                    if not location:
                        raise BrowserAutomationError("The webpage returned a redirect without a destination.")
                    if redirect >= MAX_REDIRECTS:
                        raise BrowserAutomationError("The webpage exceeded the redirect limit.")
                    current = urljoin(current, location)
                    # Validate every redirect target before any next connection.
                    validate_url_syntax(current)
                    continue
                if not 200 <= status < 300:
                    raise BrowserAutomationError(f"The webpage returned HTTP {status}.")
                content_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if content_type not in {"text/html", "application/xhtml+xml"}:
                    raise BrowserAutomationError("The target did not return a readable HTML page.")
                charset = "utf-8"
                raw_content_type = headers.get("content-type", "")
                if "charset=" in raw_content_type.lower():
                    charset = raw_content_type.lower().split("charset=", 1)[1].split(";", 1)[0].strip()
                try:
                    html = body.decode(charset, errors="replace")
                except LookupError:
                    html = body.decode("utf-8", errors="replace")
                extractor = _PageExtractor()
                extractor.feed(html)
                title, content, links, metadata = extractor.result(current)
                content = redact_secrets(content)
                links = [{"url": redact_secrets(item["url"]), "text": redact_secrets(item["text"])} for item in links]
                metadata = [{"name": redact_secrets(item["name"]), "content": redact_secrets(item["content"])} for item in metadata]
                return {
                    "requested_url": requested_url,
                    "url": current,
                    "title": redact_secrets(title),
                    "content": content,
                    "links": links,
                    "metadata": metadata,
                    "status": "success",
                    "error": "",
                    "untrusted_content": bool(prompt_injection_reason(content)),
                }
            raise BrowserAutomationError("The webpage could not be opened.")
        except (BrowserAutomationError, TimeoutError, socket.timeout, OSError, ssl.SSLError) as exc:
            if isinstance(exc, (TimeoutError, socket.timeout)):
                message = "Webpage navigation timed out."
            elif isinstance(exc, BrowserAutomationError):
                message = str(exc)
            else:
                message = f"Webpage navigation failed ({type(exc).__name__})."
            return {
                "requested_url": requested_url,
                "url": current,
                "title": "",
                "content": "",
                "links": [],
                "metadata": [],
                "status": "error",
                "error": redact_secrets(message),
                "untrusted_content": False,
            }

    def open_pages(self, urls: list[str]) -> dict[str, Any]:
        if not isinstance(urls, list) or not urls or len(urls) > MAX_PAGES:
            return {"status": "error", "pages": [], "error": f"Provide between 1 and {MAX_PAGES} public webpage URLs."}
        pages = [self.open_page(url) for url in urls]
        successful = sum(page["status"] == "success" for page in pages)
        status = "success" if successful == len(pages) else "partial" if successful else "error"
        errors = [page["error"] for page in pages if page["error"]]
        return {"status": status, "pages": pages, "error": "; ".join(errors)}


_browser = BrowserAutomation()


def browse_pages(arguments: dict[str, Any]) -> dict[str, Any]:
    """Tool entry point used by the agent after guardrail validation."""
    if isinstance(arguments.get("search_results"), dict):
        data = arguments["search_results"]
        if data.get("available") is not True or not isinstance(data.get("results"), list):
            return {"status": "error", "pages": [], "error": "Browser search_results must come from a successful web search."}
        urls = [item["url"] for item in data["results"][:MAX_PAGES] if isinstance(item, dict) and isinstance(item.get("url"), str)]
    else:
        urls = arguments.get("urls")
        if urls is None and isinstance(arguments.get("url"), str):
            urls = [arguments["url"]]
    return _browser.open_pages(urls if isinstance(urls, list) else [])


def attach_verified_sources(summary: str, dependency_outputs: list[Any]) -> str:
    """Replace model-written source sections with URLs found in verified dependencies."""
    sources: list[tuple[str, str]] = []
    seen = set()
    for value in dependency_outputs:
        if not isinstance(value, dict):
            continue
        candidates = value.get("results", []) if value.get("available") is True else []
        if isinstance(value.get("pages"), list):
            candidates = list(candidates) + value["pages"]
        for item in candidates:
            if not isinstance(item, dict) or item.get("status", "success") != "success":
                continue
            url = item.get("url")
            title = item.get("title") or url
            if isinstance(url, str) and url.startswith(("http://", "https://")) and url not in seen:
                seen.add(url)
                sources.append((str(title), url))
    if not sources:
        return summary
    # Discard any model-authored source section and unknown hyperlink URLs.
    summary = re.split(r"(?im)^\s{0,3}(?:#{1,6}\s*)?(?:sources?|references?|citations?)\s*:?\s*$", summary, maxsplit=1)[0].rstrip()
    source_urls = {url for _title, url in sources}
    def retain_actual_url(match):
        token = match.group(0).rstrip(".,;:)")
        return token if token in source_urls else ""
    summary = re.sub(r"https?://[^\s<>]+", retain_actual_url, summary)
    lines = [summary, "", "Sources:"]
    lines.extend(f"- {title}: {url}" for title, url in sources[:MAX_PAGES])
    return "\n".join(lines)
