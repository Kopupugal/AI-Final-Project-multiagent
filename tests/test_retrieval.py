import tempfile
import unittest
from pathlib import Path

from venturewise.retrieval import LocalRetriever


class LocalRetrieverTests(unittest.TestCase):
    def test_returns_matching_passages_with_stable_source_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "finland-market.md"
            source.write_text(
                "# Finland market notes\n\nFinnish students use subscription apps for study tools.",
                encoding="utf-8",
            )
            retriever = LocalRetriever(temp_dir)

            first = retriever.search("Finnish students subscription", limit=2)
            second = retriever.search("Finnish students subscription", limit=2)

        self.assertEqual(len(first), 1)
        self.assertEqual(first[0].source_id, second[0].source_id)
        self.assertEqual(first[0].title, "Finland market notes")
        self.assertIn("subscription", first[0].text)

    def test_empty_or_unmatched_corpus_returns_no_results(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            (Path(temp_dir) / "source.txt").write_text("Bananas ripen quickly.", encoding="utf-8")
            self.assertEqual(LocalRetriever(temp_dir).search("quantum computing"), [])


if __name__ == "__main__":
    unittest.main()