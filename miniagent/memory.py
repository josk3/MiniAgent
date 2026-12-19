"""Small file-based long-term memory: index, topic notes and old sessions."""

import json
import re
from pathlib import Path

from .session import SESSIONS_DIR

MEMORY_DIR = Path.home() / ".miniagent" / "memory"
INDEX = MEMORY_DIR / "MEMORY.md"
MAX_TOPIC_FILES = 5
MAX_SESSION_MATCHES = 3
MAX_SESSION_CHARS = 2000
_CJK = re.compile(r"[㐀-鿿]+")


def _terms(query: str) -> set[str]:
    terms = set(re.findall(r"[a-z0-9_-]{3,}", query.lower()))
    for group in _CJK.findall(query):
        terms.update(group[i:i + 2] for i in range(len(group) - 1))
    return terms


def _excerpt(text: str, terms: set[str]) -> str:
    lower = text.lower()
    position = min((lower.find(term) for term in terms if term in lower), default=0)
    start = max(0, position - MAX_SESSION_CHARS // 4)
    return text[start:start + MAX_SESSION_CHARS]


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def prompt_context(query: str) -> str:
    """Load the index and a few keyword-matched topic/session snippets."""
    index = _text(INDEX)
    terms = _terms(query)
    if not index and not terms:
        return ""

    topics = []
    for path in sorted(MEMORY_DIR.glob("*.md")):
        if path == INDEX:
            continue
        content = _text(path)
        searchable = f"{path.stem} {content}".lower()
        if terms and any(term in searchable for term in terms):
            topics.append((path, content))
    parts = [f"# Persistent memory index\n{index}"] if index else []
    parts.extend(f"## {path.name}\n{content}" for path, content in topics[:MAX_TOPIC_FILES])

    matches = []
    if terms:
        for path in sorted(SESSIONS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            data = _text(path)
            try:
                messages = json.loads(data).get("messages", [])
            except (json.JSONDecodeError, AttributeError):
                continue
            text = " ".join(str(message.get("content", "")) for message in messages if isinstance(message, dict))
            if not any(term in text.lower() for term in terms):
                continue
            excerpt = _excerpt(text, terms)
            matches.append(f"## Past session {path.stem}\n{excerpt}")
            if len(matches) >= MAX_SESSION_MATCHES:
                break
    parts.extend(matches)
    return "\n\n".join(parts)


def remember(name: str, content: str) -> Path:
    """Save an explicitly requested memory and add a compact index pointer."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_").lower()[:60]
    if not slug:
        raise ValueError("Memory name must contain letters or numbers")
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    path = MEMORY_DIR / f"{slug}.md"
    path.write_text(content.rstrip() + "\n", encoding="utf-8")
    index = _text(INDEX)
    pointer = f"- [{slug}]({path.name})"
    if pointer not in index:
        INDEX.write_text((index.rstrip() + "\n" if index.strip() else "# Memory index\n") + pointer + "\n", encoding="utf-8")
    return path
