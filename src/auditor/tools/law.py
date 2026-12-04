"""Labour Act tools, backed by Project 1 (bd-labour-law-rag) as a library.

Workers get raw retrieval only (no generated answers): the worker itself reasons over
the law text, and every section it cites must come from a tool result.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, Field

from auditor.tools.base import Tool

MAX_WORDS_PER_HIT = 180


@dataclass
class LawHit:
    section_id: str
    citation: str  # "§27(1)-(3A)"
    title: str
    text: str


class LawSearch(Protocol):
    def search(self, query: str, k: int) -> list[LawHit]: ...

    def section(self, section_id: str) -> list[LawHit]: ...


class RagLawSearch:
    """Adapter over Project 1's hybrid retriever (dense + BM25 + RRF + rerank)."""

    def __init__(self) -> None:
        from rag.pipeline import RAGPipeline

        self.retriever = RAGPipeline.from_settings(with_llm=False).retriever
        self._lock = threading.Lock()  # embedded Qdrant + ONNX: one query at a time

    @staticmethod
    def _hit(chunk) -> LawHit:
        return LawHit(chunk.section_id, chunk.citation, chunk.section_title, chunk.body)

    def search(self, query: str, k: int) -> list[LawHit]:
        with self._lock:
            return [self._hit(h.chunk) for h in self.retriever.retrieve(query, k)]

    def section(self, section_id: str) -> list[LawHit]:
        ids = self.retriever.by_section.get(section_id.strip().upper(), [])
        return [self._hit(self.retriever.by_id[i]) for i in ids]


def _fmt(hits: list[LawHit], max_words: int | None = MAX_WORDS_PER_HIT) -> str:
    """Search results are trimmed snippets; get_section passes max_words=None (full text)."""
    if not hits:
        return "No matching sections found."
    out = []
    for h in hits:
        words = h.text.split()
        cut = max_words is not None and len(words) > max_words
        body = " ".join(words[:max_words] if cut else words) + (" [...]" if cut else "")
        out.append(f"[{h.citation}] {h.title}\n{body}")
    return "\n\n".join(out)


class SearchArgs(BaseModel):
    query: str = Field(description="What to look up, in plain English, e.g. 'overtime rate'")


class SectionArgs(BaseModel):
    section_id: str = Field(description="Section number, e.g. '108' or '2'")


def make_law_tools(law: LawSearch, k: int = 3) -> list[Tool]:
    async def search(a: SearchArgs) -> str:
        return _fmt(await asyncio.to_thread(law.search, a.query, k))

    async def section(a: SectionArgs) -> str:
        return _fmt(await asyncio.to_thread(law.section, a.section_id), max_words=None)

    return [
        Tool("search_act", "Search the Bangladesh Labour Act, 2006 (as amended up to 2018). "
             "Returns the most relevant sections with their text.", SearchArgs, search),
        Tool("get_section", "Read the full text of one section of the Act by number.",
             SectionArgs, section),
    ]  # fmt: skip
