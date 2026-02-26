"""
src/retriever.py
Multi-modal retriever — FIXED to handle n_results=0 gracefully.
"""

from typing import List, Dict, Any
from dataclasses import dataclass, field
from rich.console import Console

from src.text_embedder import TextEmbedder
from src.image_embedder import ImageEmbedder
from src.vector_store import VectorStore

console = Console()


@dataclass
class RetrievalResult:
    content_type: str
    content: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    paper_id: str = ""


@dataclass
class RetrievalResponse:
    query: str
    text_results: List[RetrievalResult]
    image_results: List[RetrievalResult]
    table_results: List[RetrievalResult]
    all_results: List[RetrievalResult]


class MultiModalRetriever:
    def __init__(self, text_embedder, image_embedder, vector_store):
        self.text_embedder = text_embedder
        self.image_embedder = image_embedder
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        n_text_results: int = 5,
        n_image_results: int = 5,
        n_table_results: int = 3,
        text_weight: float = 0.4,
        image_weight: float = 0.4,
        table_weight: float = 0.2,
    ) -> RetrievalResponse:
        console.print(f"\n[bold blue]Retrieving for:[/] {query}")

        # Skip retrieval entirely if 0 requested
        text_results = self._retrieve_text(query, n_text_results) if n_text_results > 0 else []
        image_results = self._retrieve_images(query, n_image_results) if n_image_results > 0 else []
        table_results = self._retrieve_tables(query, n_table_results) if n_table_results > 0 else []

        all_results = self._merge_results(
            text_results, image_results, table_results,
            text_weight, image_weight, table_weight,
        )

        console.print(
            f"[green]✓[/] Retrieved: {len(text_results)} texts, "
            f"{len(image_results)} images, {len(table_results)} tables"
        )

        return RetrievalResponse(
            query=query,
            text_results=text_results,
            image_results=image_results,
            table_results=table_results,
            all_results=all_results,
        )

    def _retrieve_text(self, query, n_results):
        count = self.vector_store.text_collection.count()
        if count == 0 or n_results <= 0:
            return []
        actual_n = min(n_results, count)
        query_embedding = self.text_embedder.embed(query).tolist()
        results = self.vector_store.query_text(query_embedding=query_embedding, n_results=actual_n)
        return self._parse_chroma_results(results, "text")

    def _retrieve_images(self, query, n_results):
        count = self.vector_store.image_collection.count()
        if count == 0 or n_results <= 0:
            return []
        actual_n = min(n_results, count)
        query_embedding = self.image_embedder.embed_text(query).tolist()
        results = self.vector_store.query_images(query_embedding=query_embedding, n_results=actual_n)
        return self._parse_chroma_results(results, "image")

    def _retrieve_tables(self, query, n_results):
        count = self.vector_store.table_collection.count()
        if count == 0 or n_results <= 0:
            return []
        actual_n = min(n_results, count)
        query_embedding = self.text_embedder.embed(query).tolist()
        results = self.vector_store.query_tables(query_embedding=query_embedding, n_results=actual_n)
        return self._parse_chroma_results(results, "table")

    def _parse_chroma_results(self, results, content_type):
        parsed = []
        if not results or not results.get("ids") or not results["ids"][0]:
            return parsed

        ids = results["ids"][0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for i in range(len(ids)):
            content = documents[i] if i < len(documents) else ""
            metadata = metadatas[i] if i < len(metadatas) else {}
            distance = distances[i] if i < len(distances) else 1.0

            if content_type == "image":
                content = metadata.get("image_path", content)

            parsed.append(RetrievalResult(
                content_type=content_type,
                content=content,
                score=1.0 - distance,
                metadata=metadata,
                paper_id=metadata.get("paper_id", ""),
            ))

        return parsed

    def _merge_results(self, text_results, image_results, table_results,
                       text_weight, image_weight, table_weight):
        all_results = []
        for r in text_results:
            r.score *= text_weight
            all_results.append(r)
        for r in image_results:
            r.score *= image_weight
            all_results.append(r)
        for r in table_results:
            r.score *= table_weight
            all_results.append(r)
        all_results.sort(key=lambda x: x.score, reverse=True)
        return all_results