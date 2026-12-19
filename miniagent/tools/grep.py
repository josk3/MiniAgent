"""Content search with regex support."""

import re
from pathlib import Path
from typing import ClassVar

from .base import Tool

# skip these dirs to avoid noise
_SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".tox", "dist", "build"}


class GrepTool(Tool):
    name = "grep"
    description = (
        "Search file contents with regex. "
        "Return matching lines with path and line number, or just matching paths."
    )
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regex pattern to search for",
            },
            "path": {
                "type": "string",
                "description": "File or directory to search (default: cwd)",
            },
            "mode": {
                "type": "string",
                "enum": ["content", "files"],
                "description": "Matching lines (content, default) or one path per matching file (files).",
            },
            "include": {
                "type": "string",
                "description": "Only search files matching this glob (e.g. '*.py')",
            },
        },
        "required": ["pattern"],
    }

    def execute(self, pattern: str, path: str = ".", include: str | None = None, mode: str = "content") -> str:
        if mode not in ("content", "files"):
            return "Error: mode must be 'content' or 'files'"
        try:
            regex = re.compile(pattern)
        except re.error as e:
            return f"Invalid regex: {e}"

        base = Path(path).expanduser().resolve()
        if not base.exists():
            return f"Error: {path} not found"

        if base.is_file():
            files = [base]
            scan_truncated = False
        else:
            files, scan_truncated = self._walk(base, include)

        scan_limit_msg = "... (5000 file scan limit reached; results may be incomplete)"
        matches = []
        for fp in files:
            try:
                with fp.open(encoding="utf-8", errors="ignore") as stream:
                    for lineno, line in enumerate(stream, 1):
                        if not regex.search(line.removesuffix("\n")):
                            continue
                        matches.append(str(fp) if mode == "files" else f"{fp}:{lineno}: {line.rstrip()}")
                        if mode == "files" or len(matches) >= 200:
                            break
            except OSError:
                continue
            if len(matches) >= 200:
                matches.append("... (200 match limit reached)")
                break

        if not matches:
            matches.append("No matches found in scanned files." if scan_truncated else "No matches found.")
        if scan_truncated:
            matches.append(scan_limit_msg)
        return "\n".join(matches)

    @staticmethod
    def _walk(root: Path, include: str | None) -> tuple[list[Path], bool]:
        """Walk dir tree, skipping junk dirs."""
        results = []
        truncated = False
        for item in root.rglob(include or "*"):
            # skip junk dirs *inside* the search root - matching item.parts would
            # also catch an ancestor named e.g. "build" and hide the whole tree
            if any(part in _SKIP_DIRS for part in item.relative_to(root).parts):
                continue
            if item.is_file():
                results.append(item)
            if len(results) >= 5000:
                truncated = True
                break
        return results, truncated
