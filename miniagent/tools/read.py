"""File reading with line numbers."""

from pathlib import Path
from typing import ClassVar

from .base import Tool


class ReadFileTool(Tool):
    name = "read_file"
    description = (
        "Read a file's contents with line numbers. "
        "Always read a file before editing it."
    )
    parameters: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "Path to the file",
            },
            "offset": {
                "type": "integer",
                "description": "Start line (1-based). Default 1.",
            },
            "limit": {
                "type": "integer",
                "description": "Max lines to read. Default 2000.",
            },
            "byte_offset": {
                "type": "integer",
                "description": "For long single-line files: byte offset (0-based), reads up to 4000 bytes.",
            },
        },
        "required": ["file_path"],
    }

    def execute(self, file_path: str, offset: int = 1, limit: int = 2000, byte_offset: int | None = None) -> str:
        try:
            p = Path(file_path).expanduser().resolve()
            if not p.exists():
                return f"Error: {file_path} not found"
            if not p.is_file():
                return f"Error: {file_path} is a directory, not a file"

            if byte_offset is not None:
                if byte_offset < 0:
                    return "Error: byte_offset must be non-negative"
                with p.open("rb") as stream:
                    stream.seek(0, 2)
                    size = stream.tell()
                    stream.seek(byte_offset)
                    result = stream.read(4000).decode("utf-8", errors="replace")
                return f"Bytes {byte_offset}-{min(byte_offset + 4000, size)} of {size}: {result}"

            text = p.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()
            total = len(lines)

            start = max(0, offset - 1)
            chunk = lines[start : start + limit]
            numbered = [f"{start + i + 1}\t{ln}" for i, ln in enumerate(chunk)]
            result = "\n".join(numbered)

            if total > start + limit:
                result += f"\n... ({total} lines total, showing {start+1}-{start+len(chunk)})"
            return result or "(empty file)"
        except Exception as e:  # noqa: BLE001
            # boundary: the agent gets an error string, not a traceback
            return f"Error: {e}"
