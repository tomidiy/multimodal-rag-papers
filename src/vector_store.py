"""
src/vector_store.py
Pure Python/NumPy vector store — zero compilation dependencies.
Replaces ChromaDB for systems where hnswlib won't build.
Uses brute-force cosine similarity (fast enough for <100k vectors).
"""

import os
import json
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path
from rich.console import Console

from src.utils import get_env, ensure_dirs

console = Console()


class VectorCollection:
    """
    A single vector collection stored as NumPy arrays on disk.
    Supports add, query (brute-force cosine similarity), and persistence.
    """

    def __init__(self, name: str, persist_dir: str):
        self.name = name
        self.persist_dir = Path(persist_dir)
        self.data_file = self.persist_dir / f"{name}_data.json"
        self.embeddings_file = self.persist_dir / f"{name}_embeddings.npy"

        self.ids: List[str] = []
        self.documents: List[str] = []
        self.metadatas: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None

        self._load()

    def _load(self):
        """Load collection from disk."""
        if self.data_file.exists() and self.embeddings_file.exists():
            try:
                with open(self.data_file, "r") as f:
                    data = json.load(f)
                self.ids = data.get("ids", [])
                self.documents = data.get("documents", [])
                self.metadatas = data.get("metadatas", [])
                self.embeddings = np.load(str(self.embeddings_file))
            except Exception as e:
                console.print(f"[yellow]Warning: Could not load {self.name}: {e}[/]")
                self._reset()
        else:
            self._reset()

    def _reset(self):
        """Reset to empty collection."""
        self.ids = []
        self.documents = []
        self.metadatas = []
        self.embeddings = None

    def _save(self):
        """Persist collection to disk."""
        ensure_dirs(str(self.persist_dir))

        with open(self.data_file, "w") as f:
            json.dump({
                "ids": self.ids,
                "documents": self.documents,
                "metadatas": self.metadatas,
            }, f)

        if self.embeddings is not None:
            np.save(str(self.embeddings_file), self.embeddings)

    def count(self) -> int:
        """Number of items in collection."""
        return len(self.ids)

    def add(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
    ):
        """Add items to the collection."""
        new_embeddings = np.array(embeddings, dtype=np.float32)

        # Skip duplicates
        existing_set = set(self.ids)
        indices_to_add = [
            i for i, id_ in enumerate(ids) if id_ not in existing_set
        ]

        if not indices_to_add:
            return

        new_ids = [ids[i] for i in indices_to_add]
        new_docs = [documents[i] for i in indices_to_add]
        new_metas = [metadatas[i] for i in indices_to_add]
        new_embs = new_embeddings[indices_to_add]

        self.ids.extend(new_ids)
        self.documents.extend(new_docs)
        self.metadatas.extend(new_metas)

        if self.embeddings is None:
            self.embeddings = new_embs
        else:
            self.embeddings = np.vstack([self.embeddings, new_embs])

        self._save()

    def query(
        self,
        query_embedding: List[float],
        n_results: int = 5,
    ) -> Dict[str, Any]:
        """
        Query using brute-force cosine similarity.
        Returns results in ChromaDB-compatible format.
        """
        if self.embeddings is None or len(self.ids) == 0 or n_results <= 0:
            return {
                "ids": [[]], "documents": [[]],
                "metadatas": [[]], "distances": [[]],
            }

        n_results = min(n_results, len(self.ids))

        query_vec = np.array(query_embedding, dtype=np.float32)

        # Normalize
        query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
        emb_norms = self.embeddings / (
            np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-10
        )

        # Cosine similarity
        similarities = np.dot(emb_norms, query_norm)

        # Top-k (highest similarity = lowest distance)
        top_indices = np.argsort(similarities)[::-1][:n_results]

        result_ids = [self.ids[i] for i in top_indices]
        result_docs = [self.documents[i] for i in top_indices]
        result_metas = [self.metadatas[i] for i in top_indices]
        # Convert similarity to distance (ChromaDB convention)
        result_distances = [float(1.0 - similarities[i]) for i in top_indices]

        return {
            "ids": [result_ids],
            "documents": [result_docs],
            "metadatas": [result_metas],
            "distances": [result_distances],
        }

    def clear(self):
        """Clear all data."""
        self._reset()
        # Remove files
        if self.data_file.exists():
            os.remove(self.data_file)
        if self.embeddings_file.exists():
            os.remove(self.embeddings_file)


class VectorStore:
    """
    Pure Python vector store with 3 collections.
    Drop-in replacement for the ChromaDB version.
    """

    def __init__(self, persist_dir: Optional[str] = None):
        self.persist_dir = persist_dir or get_env(
            "CHROMA_PERSIST_DIR", "./data/vector_store"
        )
        ensure_dirs(self.persist_dir)

        console.print(f"[bold]Initializing vector store at:[/] {self.persist_dir}")

        self.text_collection = VectorCollection("text_chunks", self.persist_dir)
        self.image_collection = VectorCollection("images", self.persist_dir)
        self.table_collection = VectorCollection("tables", self.persist_dir)

        console.print(
            f"[green]✓[/] Collections: "
            f"text={self.text_collection.count()}, "
            f"images={self.image_collection.count()}, "
            f"tables={self.table_collection.count()}"
        )

    def add_text_chunks(self, ids, embeddings, documents, metadatas):
        if not ids:
            return
        self.text_collection.add(ids, embeddings, documents, metadatas)
        console.print(f"  [green]✓[/] Added {len(ids)} text chunks")

    def add_images(self, ids, embeddings, metadatas):
        if not ids:
            return
        documents = [m.get("caption", "") or "figure" for m in metadatas]
        self.image_collection.add(ids, embeddings, documents, metadatas)
        console.print(f"  [green]✓[/] Added {len(ids)} image embeddings")

    def add_tables(self, ids, embeddings, documents, metadatas):
        if not ids:
            return
        self.table_collection.add(ids, embeddings, documents, metadatas)
        console.print(f"  [green]✓[/] Added {len(ids)} table embeddings")

    def query_text(self, query_embedding, n_results=5, where=None):
        return self.text_collection.query(query_embedding, n_results)

    def query_images(self, query_embedding, n_results=5, where=None):
        return self.image_collection.query(query_embedding, n_results)

    def query_tables(self, query_embedding, n_results=3, where=None):
        return self.table_collection.query(query_embedding, n_results)

    def get_stats(self):
        return {
            "text_chunks": self.text_collection.count(),
            "images": self.image_collection.count(),
            "tables": self.table_collection.count(),
        }

    def clear_all(self):
        self.text_collection.clear()
        self.image_collection.clear()
        self.table_collection.clear()
        console.print("[yellow]All collections cleared[/]")