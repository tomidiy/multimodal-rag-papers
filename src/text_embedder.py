"""
src/text_embedder.py
Text embeddings using sentence-transformers. Runs locally.
"""

from typing import List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
from rich.console import Console

from src.utils import get_env

console = Console()


class TextEmbedder:
    """
    Generates dense text embeddings using sentence-transformers.
    Used for text→text retrieval. Fully local.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.model_name = model_name or get_env("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

        console.print(f"[bold]Loading text embedding model:[/] {self.model_name}")

        self.model = SentenceTransformer(self.model_name, device=device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

        console.print(f"[green]✓[/] Text embedder loaded. Dim: {self.embedding_dim}")

    def embed(self, text: str) -> np.ndarray:
        """Embed a single text string."""
        return self.model.encode(text, normalize_embeddings=True)

    def embed_batch(
        self,
        texts: List[str],
        batch_size: int = 64,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Embed a batch of text strings."""
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
        )