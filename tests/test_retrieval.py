import tempfile
import unittest
from pathlib import Path

from venturewise.agents import MarketIntelligenceAgent
from venturewise.models import StartupBrief, VentureState
from venturewise.retrieval import LocalRetriever


class LocalRetrieverTests(unittest.TestCase):
    def test_returns_matching_passages_with_stable_source_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "finland-market.md"
            source.write_text(
                "# Finland market notes\nURL: https://example.org/students\nPublished: 2026-01-15\n\n"
                "Finnish students use subscription apps for study tools.",
                encoding="utf-8",
            )
            retriever = LocalRetriever(temp_dir)

            first = retriever.search("Finnish students subscription", limit=2)
            second = retriever.search("Finnish students subscription", limit=2)

        self.assertEqual(len(first), 1)
        self.assertEqual(first[0].source_id, second[0].source_id)
        self.assertEqual(first[0].title, "Finland market notes")
        self.assertIn("subscription", first[0].text)
        self.assertEqual(first[0].url, "https://example.org/students")
        self.assertEqual(first[0].published_date, "2026-01-15")

    def test_long_paragraphs_are_chunked_with_bounded_overlap(self) -> None:
        words = [f"term{i}" for i in range(500)]
        chunks = LocalRetriever._chunk(" ".join(words))
        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(len(chunk.split()) <= LocalRetriever.WORDS_PER_CHUNK for chunk in chunks))
        self.assertTrue(set(chunks[0].split()[-LocalRetriever.OVERLAP_WORDS:]) & set(chunks[1].split()))

    def test_empty_or_unmatched_corpus_returns_no_results(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            (Path(temp_dir) / "source.txt").write_text("Bananas ripen quickly.", encoding="utf-8")
            self.assertEqual(LocalRetriever(temp_dir).search("quantum computing"), [])

    def test_market_agent_discards_unretrieved_model_citations(self) -> None:
        class FakeClient:
            def __init__(self, source_id: str) -> None:
                self.source_id = source_id

            def generate_json(self, _prompt: str) -> dict[str, object]:
                return {
                    "findings": [f"Supported passage [{self.source_id}]; false claim [src-invented]"],
                    "assumptions": [],
                    "evidence_ids": [self.source_id, "src-invented"],
                }

        with tempfile.TemporaryDirectory() as temp_dir:
            (Path(temp_dir) / "research.md").write_text(
                "# Education market\n\nUniversity students use education subscription tools.",
                encoding="utf-8",
            )
            brief = StartupBrief(
                idea="Education subscription app",
                industry="Education technology",
                target_market="University students",
                budget_eur=1000,
            )
            retriever = LocalRetriever(temp_dir)
            valid_source_id = retriever.search(
                f"{brief.idea} {brief.industry} {brief.target_market} customer market competitors"
            )[0].source_id
            result = MarketIntelligenceAgent(
                client=FakeClient(valid_source_id), retriever=retriever
            ).run(VentureState(brief=brief))

        self.assertTrue(result.evidence_ids)
        self.assertIn(valid_source_id, result.evidence_ids)
        self.assertNotIn("src-invented", result.evidence_ids)
        self.assertIn("unverified citation removed", result.findings[0])
        validation = next(event for event in result.events if event.get("tool") == "validate_evidence_ids")
        self.assertEqual(validation["result"]["invalid_ids"], ["src-invented"])


if __name__ == "__main__":
    unittest.main()