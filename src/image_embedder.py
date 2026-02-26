"""
src/image_embedder.py
CLIP-based image embedding using open_clip.
Runs entirely locally — no API calls.
"""

from typing import List, Optional
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from rich.console import Console

from src.utils import get_env

console = Console()


class ImageEmbedder:
    """
    Uses OpenCLIP to generate embeddings for images and text queries.
    Enables cross-modal retrieval: text query → relevant images.
    Runs 100% locally.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        pretrained: Optional[str] = None,
        device: Optional[str] = None,
    ):
        import open_clip

        self.model_name = model_name or get_env("CLIP_MODEL", "ViT-B-32")
        self.pretrained = pretrained or get_env("CLIP_PRETRAINED", "laion2b_s34b_b79k")

        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        console.print(
            f"[bold]Loading CLIP model:[/] {self.model_name} "
            f"(pretrained={self.pretrained}) on {self.device}"
        )

        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            self.model_name,
            pretrained=self.pretrained,
            device=self.device,
        )
        self.tokenizer = open_clip.get_tokenizer(self.model_name)
        self.model.eval()
        self.embedding_dim = self.model.visual.output_dim

        console.print(f"[green]✓[/] CLIP loaded. Embedding dim: {self.embedding_dim}")

    @torch.no_grad()
    def embed_image(self, image_path: str) -> np.ndarray:
        """Generate CLIP embedding for a single image."""
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.preprocess(image).unsqueeze(0).to(self.device)

        embedding = self.model.encode_image(image_tensor)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)

        return embedding.cpu().numpy().flatten()

    @torch.no_grad()
    def embed_images_batch(
        self, image_paths: List[str], batch_size: int = 32
    ) -> np.ndarray:
        """Generate CLIP embeddings for multiple images."""
        all_embeddings = []

        for i in tqdm(
            range(0, len(image_paths), batch_size),
            desc="Embedding images",
            disable=len(image_paths) < batch_size,
        ):
            batch_paths = image_paths[i: i + batch_size]
            batch_tensors = []

            for path in batch_paths:
                try:
                    image = Image.open(path).convert("RGB")
                    tensor = self.preprocess(image)
                    batch_tensors.append(tensor)
                except Exception as e:
                    console.print(f"[yellow]Skipping {path}: {e}[/]")
                    batch_tensors.append(torch.zeros(3, 224, 224))

            batch = torch.stack(batch_tensors).to(self.device)
            embeddings = self.model.encode_image(batch)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            all_embeddings.append(embeddings.cpu().numpy())

        return np.concatenate(all_embeddings, axis=0) if all_embeddings else np.array([])

    @torch.no_grad()
    def embed_text(self, text: str) -> np.ndarray:
        """Generate CLIP text embedding for cross-modal image retrieval."""
        tokens = self.tokenizer([text]).to(self.device)
        text_embedding = self.model.encode_text(tokens)
        text_embedding = text_embedding / text_embedding.norm(dim=-1, keepdim=True)

        return text_embedding.cpu().numpy().flatten()

    @torch.no_grad()
    def embed_texts_batch(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """Generate CLIP text embeddings for multiple queries."""
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i: i + batch_size]
            tokens = self.tokenizer(batch_texts).to(self.device)
            embeddings = self.model.encode_text(tokens)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            all_embeddings.append(embeddings.cpu().numpy())

        return np.concatenate(all_embeddings, axis=0) if all_embeddings else np.array([])

    def compute_similarity(
        self, query_embedding: np.ndarray, candidate_embeddings: np.ndarray
    ) -> np.ndarray:
        """Compute cosine similarity (embeddings should already be normalized)."""
        return np.dot(candidate_embeddings, query_embedding)