"""Step 1 of RAG: cut documents into chunks small enough to search precisely.

Why chunk at all? We search by comparing the QUESTION to each chunk. One vector for a
whole 10-page document is a blurry average of everything in it; one vector per section
is sharp. But chunks too small lose context ("it must be 0.70" - what must?).
Our rule: one chunk per Markdown section (## heading), long sections split by paragraph,
and every chunk keeps its document title + heading so it still makes sense on its own.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

MAX_CHUNK_CHARS = 1500


class Chunk(BaseModel):
    source: str  # "knowledge/spec_workspace.md"
    heading: str  # "Workspace limits"
    text: str

    def for_embedding(self) -> str:
        """What we actually embed: context first, so the vector knows what the text is about."""
        return f"{self.source} > {self.heading}\n{self.text}"


def _split_long(text: str) -> list[str]:
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]
    parts, current = [], ""
    for paragraph in text.split("\n\n"):
        if current and len(current) + len(paragraph) > MAX_CHUNK_CHARS:
            parts.append(current.strip())
            current = ""
        current += paragraph + "\n\n"
    if current.strip():
        parts.append(current.strip())
    return parts


def chunk_markdown(markdown: str, source: str) -> list[Chunk]:
    title = source
    heading = "Introduction"
    sections: list[tuple[str, list[str]]] = [(heading, [])]

    for line in markdown.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            sections.append((line[3:].strip(), []))
        else:
            sections[-1][1].append(line)

    chunks = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        for part in _split_long(body):
            chunks.append(Chunk(source=source, heading=f"{title} > {heading}", text=part))
    return chunks


def chunk_folder(folder: Path, root: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(folder.glob("*.md")):
        source = path.relative_to(root).as_posix()
        chunks += chunk_markdown(path.read_text(encoding="utf-8"), source)
    return chunks
