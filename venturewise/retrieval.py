"""Small lexical retriever for user-curated .txt and .md source documents."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re


@dataclass(frozen=True)
class Passage:
    source_id: str
    title: str
    source: str
    text: str
    score: int

    def to_dict(self) -> dict[str, object]:
        return {
            "source_id": self.source_id,
            "title": self.title,
            "source": self.source,
            "text": self.text,
            "score": self.score,
        }


class LocalRetriever:
    """Rank paragraphs by query-term overlap; this is lexical search, not embeddings."""

    def __init__(self, directory: str | Path = "knowledge") -> None:
        self.directory = Path(directory)

    def search(self, query: str, limit: int = 4) -> list[Passage]:
        if limit < 1:
            return []
        terms = {term.lower() for term in re.findall(r"[\w-]+", query) if len(term) > 2}
        if not terms or not self.directory.is_dir():
            return []

        results = []
        for path in sorted((*self.directory.rglob("*.txt"), *self.directory.rglob("*.md"))):
            try:
                raw = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            paragraphs = [
                re.sub(r"\s+", " ", part).strip()
                for part in re.split(r"\n\s*\n", raw)
                if part.strip()
            ]
            if not paragraphs:
                continue
            title = paragraphs[0].removeprefix("# ")[:120]
            source = path.relative_to(self.directory).as_posix()
            source_id = "src-" + hashlib.sha256(source.encode("utf-8")).hexdigest()[:10]
            for paragraph in paragraphs:
                score = sum(len(re.findall(rf"\b{re.escape(term)}\b", paragraph, re.I)) for term in terms)
                if score:
                    results.append(Passage(source_id, title, source, paragraph[:1400], score))
        return sorted(results, key=lambda passage: (-passage.score, passage.source))[:limit]