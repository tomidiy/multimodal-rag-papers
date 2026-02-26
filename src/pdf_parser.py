"""
src/pdf_parser.py
PDF parsing using PyMuPDF (fitz).
Extracts text, images, and metadata from scientific papers.
"""

import os
import io
import fitz  # PyMuPDF
from pathlib import Path
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, field
from PIL import Image
from tqdm import tqdm
from rich.console import Console

from src.utils import compute_file_hash, chunk_text, save_json, ensure_dirs

console = Console()


@dataclass
class ExtractedImage:
    """Represents an extracted image from a PDF."""
    image_path: str
    page_number: int
    image_index: int
    width: int
    height: int
    caption: str = ""
    surrounding_text: str = ""
    paper_id: str = ""


@dataclass
class ExtractedText:
    """Represents an extracted text chunk from a PDF."""
    text: str
    page_number: int
    chunk_index: int
    paper_id: str = ""
    section: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedPaper:
    """Complete parsed paper with all extracted content."""
    paper_id: str
    filename: str
    filepath: str
    title: str
    full_text: str
    text_chunks: List[ExtractedText]
    images: List[ExtractedImage]
    metadata: Dict[str, Any]
    num_pages: int


class PDFParser:
    """
    Parses scientific PDFs using PyMuPDF.
    Extracts text, images, and structural information.
    """

    def __init__(
        self,
        output_dir: str = "data/extracted",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        min_image_size: int = 100,
        image_format: str = "png",
    ):
        self.output_dir = Path(output_dir)
        self.text_dir = self.output_dir / "texts"
        self.image_dir = self.output_dir / "images"
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_image_size = min_image_size
        self.image_format = image_format

        ensure_dirs(str(self.text_dir), str(self.image_dir))

    def parse_pdf(self, pdf_path: str) -> ParsedPaper:
        """
        Parse a single PDF file and extract all content.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            ParsedPaper object with all extracted content
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        paper_id = compute_file_hash(str(pdf_path))
        console.print(f"[bold blue]Parsing:[/] {pdf_path.name} (ID: {paper_id})")

        doc = fitz.open(str(pdf_path))

        metadata = self._extract_metadata(doc)
        title = metadata.get("title", "") or self._extract_title(doc)
        full_text, page_texts = self._extract_text(doc)
        text_chunks = self._create_text_chunks(full_text, page_texts, paper_id)
        images = self._extract_images(doc, paper_id, page_texts)

        doc.close()

        paper = ParsedPaper(
            paper_id=paper_id,
            filename=pdf_path.name,
            filepath=str(pdf_path),
            title=title,
            full_text=full_text,
            text_chunks=text_chunks,
            images=images,
            metadata=metadata,
            num_pages=len(page_texts),
        )

        self._save_extracted_data(paper)

        console.print(
            f"  [green]✓[/] Extracted {len(text_chunks)} text chunks, "
            f"{len(images)} images from {len(page_texts)} pages"
        )

        return paper

    def parse_directory(self, pdf_dir: str) -> List[ParsedPaper]:
        """Parse all PDFs in a directory."""
        from src.utils import get_all_pdfs

        pdf_files = get_all_pdfs(pdf_dir)
        if not pdf_files:
            console.print(f"[yellow]No PDFs found in {pdf_dir}[/]")
            return []

        console.print(f"[bold]Found {len(pdf_files)} PDFs to parse[/]")
        papers = []

        for pdf_path in tqdm(pdf_files, desc="Parsing PDFs"):
            try:
                paper = self.parse_pdf(pdf_path)
                papers.append(paper)
            except Exception as e:
                console.print(f"[red]Error parsing {pdf_path}: {e}[/]")
                continue

        return papers

    def _extract_metadata(self, doc: fitz.Document) -> Dict[str, Any]:
        """Extract PDF metadata."""
        meta = doc.metadata
        return {
            "title": meta.get("title", ""),
            "author": meta.get("author", ""),
            "subject": meta.get("subject", ""),
            "keywords": meta.get("keywords", ""),
            "creator": meta.get("creator", ""),
            "producer": meta.get("producer", ""),
            "creation_date": meta.get("creationDate", ""),
            "modification_date": meta.get("modDate", ""),
            "num_pages": doc.page_count,
        }

    def _extract_title(self, doc: fitz.Document) -> str:
        """Extract title from first page using largest font heuristic."""
        if doc.page_count == 0:
            return "Unknown Title"

        first_page = doc[0]
        blocks = first_page.get_text("dict")["blocks"]

        max_size = 0
        title_text = ""

        for block in blocks:
            if "lines" in block:
                for line in block["lines"]:
                    for span in line["spans"]:
                        if span["size"] > max_size and len(span["text"].strip()) > 3:
                            max_size = span["size"]
                            title_text = span["text"].strip()

        return title_text or "Unknown Title"

    def _extract_text(self, doc: fitz.Document) -> Tuple[str, List[Dict]]:
        """Extract text from all pages."""
        full_text_parts = []
        page_texts = []

        for page_num in range(doc.page_count):
            page = doc[page_num]
            text = page.get_text("text")
            full_text_parts.append(text)
            page_texts.append({
                "page_number": page_num + 1,
                "text": text,
            })

        full_text = "\n\n".join(full_text_parts)
        return full_text, page_texts

    def _create_text_chunks(
        self, full_text: str, page_texts: List[Dict], paper_id: str
    ) -> List[ExtractedText]:
        """Create overlapping text chunks with page tracking."""
        chunks = chunk_text(full_text, self.chunk_size, self.chunk_overlap)
        extracted_chunks = []

        for i, chunk in enumerate(chunks):
            page_num = self._find_chunk_page(chunk, page_texts)
            extracted_chunks.append(
                ExtractedText(
                    text=chunk,
                    page_number=page_num,
                    chunk_index=i,
                    paper_id=paper_id,
                    section=self._detect_section(chunk),
                    metadata={
                        "char_count": len(chunk),
                        "word_count": len(chunk.split()),
                    },
                )
            )

        return extracted_chunks

    def _find_chunk_page(self, chunk: str, page_texts: List[Dict]) -> int:
        """Find which page a text chunk belongs to."""
        search_text = chunk[:100]
        for page_info in page_texts:
            if search_text in page_info["text"]:
                return page_info["page_number"]
        return 1

    def _detect_section(self, text: str) -> str:
        """Detect which section a chunk belongs to (heuristic)."""
        text_lower = text.lower()[:200]
        sections = [
            "abstract", "introduction", "methods", "methodology",
            "results", "discussion", "conclusion", "references",
            "acknowledgment", "supplementary", "appendix",
            "experimental", "theoretical", "background",
        ]
        for section in sections:
            if section in text_lower:
                return section
        return "body"

    def _extract_images(
        self, doc: fitz.Document, paper_id: str, page_texts: List[Dict]
    ) -> List[ExtractedImage]:
        """Extract images from the PDF."""
        extracted_images = []
        paper_image_dir = self.image_dir / paper_id
        ensure_dirs(str(paper_image_dir))

        for page_num in range(doc.page_count):
            page = doc[page_num]
            image_list = page.get_images(full=True)

            for img_index, img_info in enumerate(image_list):
                try:
                    xref = img_info[0]
                    base_image = doc.extract_image(xref)

                    if base_image is None:
                        continue

                    image_bytes = base_image["image"]
                    pil_image = Image.open(io.BytesIO(image_bytes))

                    if (pil_image.width < self.min_image_size or
                            pil_image.height < self.min_image_size):
                        continue

                    if pil_image.mode not in ("RGB", "L"):
                        pil_image = pil_image.convert("RGB")

                    image_filename = f"page{page_num+1}_img{img_index}.{self.image_format}"
                    image_path = paper_image_dir / image_filename
                    pil_image.save(str(image_path))

                    caption = self._extract_caption(page)
                    surrounding_text = (
                        page_texts[page_num]["text"][:500]
                        if page_num < len(page_texts) else ""
                    )

                    extracted_images.append(
                        ExtractedImage(
                            image_path=str(image_path),
                            page_number=page_num + 1,
                            image_index=img_index,
                            width=pil_image.width,
                            height=pil_image.height,
                            caption=caption,
                            surrounding_text=surrounding_text,
                            paper_id=paper_id,
                        )
                    )

                except Exception as e:
                    console.print(
                        f"  [yellow]Warning: Could not extract image "
                        f"{img_index} from page {page_num+1}: {e}[/]"
                    )
                    continue

        return extracted_images

    def _extract_caption(self, page: fitz.Page) -> str:
        """Extract figure/table captions from the page."""
        blocks = page.get_text("dict")["blocks"]
        captions = []

        for block in blocks:
            if "lines" in block:
                block_text = ""
                for line in block["lines"]:
                    for span in line["spans"]:
                        block_text += span["text"]

                block_text = block_text.strip()
                lower = block_text.lower()

                if (lower.startswith("figure") or lower.startswith("fig.") or
                        lower.startswith("fig ") or lower.startswith("table")):
                    captions.append(block_text)

        return " | ".join(captions) if captions else ""

    def _save_extracted_data(self, paper: ParsedPaper) -> None:
        """Save extracted data to JSON files."""
        text_data = {
            "paper_id": paper.paper_id,
            "filename": paper.filename,
            "title": paper.title,
            "num_pages": paper.num_pages,
            "metadata": paper.metadata,
            "chunks": [
                {
                    "text": c.text,
                    "page_number": c.page_number,
                    "chunk_index": c.chunk_index,
                    "section": c.section,
                    "metadata": c.metadata,
                }
                for c in paper.text_chunks
            ],
        }
        save_json(text_data, str(self.text_dir / f"{paper.paper_id}.json"))

        image_data = {
            "paper_id": paper.paper_id,
            "images": [
                {
                    "image_path": img.image_path,
                    "page_number": img.page_number,
                    "image_index": img.image_index,
                    "width": img.width,
                    "height": img.height,
                    "caption": img.caption,
                    "surrounding_text": img.surrounding_text,
                }
                for img in paper.images
            ],
        }
        save_json(image_data, str(self.text_dir / f"{paper.paper_id}_images.json"))