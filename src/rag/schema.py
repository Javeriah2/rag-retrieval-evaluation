"""Data types shared by every stage of the pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """A piece of a document, with the details needed to cite it."""

    id: str
    text: str
    title: str = ""
    section: str = ""
    page: int | None = None

    @property
    def search_text(self) -> str:
        """Title + body: the text that both retrievers index."""
        return f"{self.title} {self.text}"


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    score: float
