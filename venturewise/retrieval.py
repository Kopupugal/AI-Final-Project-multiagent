"""Small lexical retriever for user-curated .txt and .md source documents."""

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re


@dataclass(frozen=True)
class Passage:
    source_id: str
    title: str
    source: str
    text: str
    score: int
    url: str | None = None
    published_date: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "source_id": self.source_id,
            "title": self.title,
            "source": self.source,
            "text": self.text,
            "score": self.score,
            "url": self.url,
            "published_date": self.published_date,
        }


class LocalRetriever:
    """Chunk and rank curated files with a small BM25-like lexical score (no embeddings)."""

    STOP_WORDS = {
        "and", "are", "for", "from", "how", "into", "market", "our", "that",
        "the", "their", "them", "this", "with", "what", "when", "where", "which",
        "who", "will", "your", "customer", "customers", "industry", "business",
    }
    WORDS_PER_CHUNK = 220
    OVERLAP_WORDS = 35

    def __init__(self, directory: str | Path = "knowledge") -> None:
        self.directory = Path(directory)

    def search(self, query: str, limit: int = 4) -> list[Passage]:
        if limit < 1:
            return []
        terms = {
            term.lower() for term in re.findall(r"[\w-]+", query)
            if len(term) > 2 and term.lower() not in self.STOP_WORDS
        }
        if not terms or not self.directory.is_dir():
            return []
        
        chunks = self.load_passages()

        if not chunks:
            return []
        document_frequency = {
            term: sum(bool(re.search(rf"\b{re.escape(term)}\b", chunk.text, re.I)) for chunk in chunks)
            for term in terms
        }
        average_length = sum(len(chunk.text.split()) for chunk in chunks) / len(chunks)
        scored = []
        for chunk in chunks:
            words = len(chunk.text.split()) or 1
            score = 0.0
            for term in terms:
                frequency = len(re.findall(rf"\b{re.escape(term)}\b", chunk.text, re.I))
                if not frequency:
                    continue
                inverse_frequency = math.log1p(
                    (len(chunks) - document_frequency[term] + 0.5)
                    / (document_frequency[term] + 0.5)
                )
                normalization = frequency + 1.2 * (0.25 + 0.75 * words / max(average_length, 1))
                score += inverse_frequency * frequency * 2.2 / normalization
            if score:
                scored.append(Passage(
                    source_id=chunk.source_id,
                    title=chunk.title,
                    source=chunk.source,
                    text=chunk.text,
                    score=round(score * 1000),
                    url=chunk.url,
                    published_date=chunk.published_date,
                ))
        return sorted(scored, key=lambda passage: (-passage.score, passage.source))[:limit]


    def load_passages(self) -> list[Passage]:
        if not self.directory.is_dir():
            return []

        chunks: list[Passage] = []

        paths = sorted(
            set(self.directory.rglob("*.txt"))
            | set(self.directory.rglob("*.md"))
        )

        for path in paths:
            try:
                raw = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue

            if not raw.strip():
                continue

            source = path.relative_to(
                self.directory
            ).as_posix()

            source_id = "src-" + hashlib.sha256(
                source.encode("utf-8")
            ).hexdigest()[:10]

            headings = re.findall(
                r"^\s*#\s+(.+?)\s*$",
                raw,
                flags=re.MULTILINE,
            )

            title = (
                headings[0][:120]
                if headings
                else path.stem.replace("_", " ")[:120]
            )

            url_match = re.search(
                r"^\s*(?:source\s+)?url\s*:\s*(\S+)",
                raw,
                re.I | re.M,
            )

            date_match = re.search(
                r"^\s*(?:published|date|updated)\s*:"
                r"\s*(\d{4}(?:-\d{2}(?:-\d{2})?)?)\s*$",
                raw,
                re.I | re.M,
            )

            content = re.sub(
                r"(?im)^\s*(?:source\s+)?url\s*:\s*\S+\s*$|"
                r"^\s*(?:published|date|updated)\s*:"
                r"\s*\d{4}(?:-\d{2}(?:-\d{2})?)?\s*$",
                "",
                raw,
            )

            paragraphs = [
                re.sub(r"\s+", " ", part).strip()
                for part in re.split(r"\n\s*\n", content)
                if part.strip()
            ]

            for paragraph in paragraphs:
                if paragraph.startswith("#"):
                    continue

                for chunk in self._chunk(paragraph):
                    chunks.append(Passage(
                        source_id=source_id,
                        title=title,
                        source=source,
                        text=chunk,
                        score=0,
                        url=(
                            url_match.group(1)
                            if url_match else None
                        ),
                        published_date=(
                            date_match.group(1)
                            if date_match else None
                        ),
                    ))

        return chunks


    @classmethod
    def _chunk(cls, paragraph: str) -> list[str]:
        words = paragraph.split()
        if not words:
            return []
        if len(words) <= cls.WORDS_PER_CHUNK:
            return [paragraph]
        chunks = []
        stride = cls.WORDS_PER_CHUNK - cls.OVERLAP_WORDS
        for start in range(0, len(words), stride):
            text = " ".join(words[start:start + cls.WORDS_PER_CHUNK])
            if text:
                chunks.append(text)
            if start + cls.WORDS_PER_CHUNK >= len(words):
                break
        return chunks