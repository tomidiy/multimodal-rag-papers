"""
src/utils.py
Utility functions used across the project.
"""

import os
import json
import hashlib
import base64
from pathlib import Path
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()


def get_project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).parent.parent


def get_env(key: str, default: str = None) -> str:
    """Safely get environment variable."""
    value = os.getenv(key, default)
    if value is None:
        raise ValueError(
            f"Environment variable '{key}' not set. Check your .env file."
        )
    return value


def compute_file_hash(filepath: str) -> str:
    """Compute SHA256 hash of a file for dedup/ID generation."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()[:16]


def encode_image_to_base64(image_path: str) -> str:
    """Encode an image file to base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def save_json(data: Any, filepath: str) -> None:
    """Save data as JSON."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(filepath: str) -> Any:
    """Load data from JSON."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dirs(*dirs: str) -> None:
    """Ensure directories exist."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def get_all_pdfs(directory: str) -> List[str]:
    """Get all PDF files in a directory."""
    pdf_dir = Path(directory)
    return sorted([str(p) for p in pdf_dir.glob("*.pdf")])


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> List[str]:
    """
    Split text into overlapping chunks.

    Args:
        text: Input text to chunk
        chunk_size: Maximum characters per chunk
        overlap: Number of overlapping characters between chunks

    Returns:
        List of text chunks
    """
    if not text or not text.strip():
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        if len(current_chunk) + len(para) + 2 > chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            if overlap > 0:
                current_chunk = current_chunk[-overlap:] + "\n\n" + para
            else:
                current_chunk = para
        else:
            current_chunk = (current_chunk + "\n\n" + para) if current_chunk else para

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks