
"""Semantic retrieval using Sentence Transformers and ChromaDB."""

from dataclasses import replace
from uuid import uuid4
import chromadb
from sentence_transformers import SentenceTransformer

from venturewise.retrieval import LocalRetriever, Passage


class SemanticRetriever(LocalRetriever):

    def __init__(
        self,
        directory="knowledge",
        min_similarity=0.25,
    ):
        super().__init__(directory)

        self.min_similarity = min_similarity
        self.model = None
        self.collection = None
        self.passages = {}

    def build_index(self):
        chunks = self.load_passages()

        if not chunks:
            return

        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

        self.client = chromadb.EphemeralClient()

        self.collection = self.client.create_collection(
            name=f"venturewise_{uuid4().hex}",
            configuration={
                "hnsw": {"space": "cosine"}
            },
        )

        ids = [
            f"{chunk.source_id}-{i}"
            for i, chunk in enumerate(chunks)
        ]

        documents = [
            chunk.text for chunk in chunks
        ]

        embeddings = self.model.encode(
            documents,
            normalize_embeddings=True,
        ).tolist()

        self.passages = dict(zip(ids, chunks))

        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
        )

    def search(
        self, query: str, limit: int = 4
    ) -> list[Passage]:

        if not query.strip() or limit < 1:
            return []

        if self.collection is None:
            self.build_index()

        if self.collection is None:
            return []

        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True,
        ).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(
                limit, self.collection.count()
            ),
            include=["distances"],
        )

        passages = []

        for chunk_id, distance in zip(
            results["ids"][0],
            results["distances"][0],
        ):
            similarity = 1 - distance

            if similarity < self.min_similarity:
                continue

            passage = self.passages[chunk_id]

            passages.append(replace(
                passage,
                score=round(similarity * 1000),
            ))

        return passages
