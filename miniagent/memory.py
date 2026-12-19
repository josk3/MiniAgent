"""Small file-based long-term memory: index, topic notes and old sessions."""

import json
import re
from pathlib import Path

from .session import SESSIONS_DIR

MEMORY_DIR = Path.home() / ".miniagent" / "memory"
INDEX = MEMORY_DIR / "MEMORY.md"
MAX_TOPIC_FILES = 5
MAX_SESSION_MATCHES = 3
MAX_EXCERPT_CHARS = 2000
_CJK = re.compile(r"[㐀-鿿]+")


def _terms(query: str) -> set[str]:
    terms = set(re.findall(r"[a-z0-9_-]{3,}", query.lower()))
    for group in _CJK.findall(query):
        terms.update(group[i:i + 2] for i in range(len(group) - 1))
    return terms


def _excerpt(text: str, terms: set[str]) -> str:
    if len(text) <= MAX_EXCERPT_CHARS:
        return text
    lower = text.lower()
    position = min((lower.find(term) for term in terms if term in lower), default=0)
    start = max(0, position - MAX_EXCERPT_CHARS // 4)
    return text[start:start + MAX_EXCERPT_CHARS]


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def prompt_context(query: str) -> str:
    """Load the index and a few keyword-matched topic/session snippets."""
    index = _text(INDEX)
    terms = _terms(query)
    parts = [f"# Persistent memory index\n{index}"] if index else []
    if not terms:
        return "".join(parts)

    topics = []
    for path in sorted(MEMORY_DIR.glob("*.md")):
        if path == INDEX:
            continue
        content = _text(path)
        name, body = path.stem.lower(), content.lower()
        score = sum(2 * (term in name) + (term in body) for term in terms)
        if score:
            topics.append((score, path, content))
    topics.sort(key=lambda item: item[0], reverse=True)  # ties keep filename order
    for _, path, content in topics[:MAX_TOPIC_FILES]:
        excerpt = _excerpt(content, terms)
        note = f" (excerpt; read_file: {path})" if len(excerpt) < len(content) else ""
        parts.append(f"## {path.name}{note}\n{excerpt}")

    matches = []
    for path in sorted(SESSIONS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        data = _text(path)
        try:
            messages = json.loads(data).get("messages", [])
        except (json.JSONDecodeError, AttributeError):
            continue
        text = " ".join(str(message.get("content", "")) for message in messages if isinstance(message, dict))
        lower = text.lower()
        if not any(term in lower for term in terms):
            continue
        matches.append(f"## Past session {path.stem}\n{_excerpt(text, terms)}")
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
