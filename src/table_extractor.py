"""
src/table_extractor.py
Table extraction from PDFs using pdfplumber with PyMuPDF fallback.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import pandas as pd
from rich.console import Console

from src.utils import save_json, ensure_dirs

console = Console()


@dataclass
class ExtractedTable:
    """Represents an extracted table."""
    table_id: str
    paper_id: str
    page_number: int
    table_index: int
    headers: List[str]
    rows: List[List[str]]
    caption: str
    markdown: str
    csv_path: str


class TableExtractor:
    """
    Extracts tables from PDFs.
    Primary: pdfplumber
    Fallback: PyMuPDF's built-in table finder
    """

    def __init__(self, output_dir: str = "data/extracted/tables"):
        self.output_dir = Path(output_dir)
        ensure_dirs(str(self.output_dir))

    def extract_tables_pdfplumber(
        self, pdf_path: str, paper_id: str
    ) -> List[ExtractedTable]:
        """Extract tables using pdfplumber."""
        import pdfplumber

        tables = []

        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_tables = page.extract_tables()

                    if not page_tables:
                        continue

                    for table_idx, table_data in enumerate(page_tables):
                        if not table_data or len(table_data) < 2:
                            continue

                        cleaned = self._clean_table(table_data)
                        if not cleaned:
                            continue

                        headers = cleaned[0]
                        rows = cleaned[1:]
                        markdown = self._table_to_markdown(headers, rows)

                        table_id = f"{paper_id}_p{page_num+1}_t{table_idx}"
                        csv_path = str(self.output_dir / f"{table_id}.csv")

                        df = pd.DataFrame(rows, columns=headers)
                        df.to_csv(csv_path, index=False)

                        caption = self._find_table_caption(page)

                        tables.append(
                            ExtractedTable(
                                table_id=table_id,
                                paper_id=paper_id,
                                page_number=page_num + 1,
                                table_index=table_idx,
                                headers=headers,
                                rows=rows,
                                caption=caption,
                                markdown=markdown,
                                csv_path=csv_path,
                            )
                        )

        except Exception as e:
            console.print(f"[yellow]pdfplumber failed, trying PyMuPDF fallback: {e}[/]")
            tables = self.extract_tables_pymupdf(pdf_path, paper_id)

        return tables

    def extract_tables_pymupdf(
        self, pdf_path: str, paper_id: str
    ) -> List[ExtractedTable]:
        """Fallback: Extract tables using PyMuPDF's built-in table finder."""
        import fitz

        tables = []
        doc = fitz.open(pdf_path)

        for page_num in range(doc.page_count):
            page = doc[page_num]

            try:
                tab_finder = page.find_tables()

                for table_idx, table in enumerate(tab_finder.tables):
                    table_data = table.extract()

                    if not table_data or len(table_data) < 2:
                        continue

                    cleaned = self._clean_table(table_data)
                    if not cleaned:
                        continue

                    headers = cleaned[0]
                    rows = cleaned[1:]
                    markdown = self._table_to_markdown(headers, rows)

                    table_id = f"{paper_id}_p{page_num+1}_t{table_idx}"
                    csv_path = str(self.output_dir / f"{table_id}.csv")

                    df = pd.DataFrame(rows, columns=headers)
                    df.to_csv(csv_path, index=False)

                    tables.append(
                        ExtractedTable(
                            table_id=table_id,
                            paper_id=paper_id,
                            page_number=page_num + 1,
                            table_index=table_idx,
                            headers=headers,
                            rows=rows,
                            caption="",
                            markdown=markdown,
                            csv_path=csv_path,
                        )
                    )

            except AttributeError:
                continue
            except Exception as e:
                console.print(
                    f"[yellow]Table extraction failed on page {page_num+1}: {e}[/]"
                )
                continue

        doc.close()
        return tables

    def _clean_table(self, table_data: List[List]) -> Optional[List[List[str]]]:
        """Clean extracted table data."""
        if not table_data:
            return None

        cleaned = []
        for row in table_data:
            cleaned_row = [
                str(cell).strip().replace("\n", " ") if cell is not None else ""
                for cell in row
            ]
            cleaned.append(cleaned_row)

        max_cols = max(len(row) for row in cleaned) if cleaned else 0
        for row in cleaned:
            while len(row) < max_cols:
                row.append("")

        return cleaned if len(cleaned) >= 2 else None

    def _table_to_markdown(self, headers: List[str], rows: List[List[str]]) -> str:
        """Convert table to markdown format for text embedding."""
        if not headers:
            return ""

        md = "| " + " | ".join(headers) + " |\n"
        md += "| " + " | ".join(["---"] * len(headers)) + " |\n"
        for row in rows:
            md += "| " + " | ".join(row) + " |\n"

        return md

    def _find_table_caption(self, page) -> str:
        """Try to find table caption on the page."""
        text = page.extract_text() or ""
        lines = text.split("\n")

        for line in lines:
            lower = line.strip().lower()
            if lower.startswith("table") and any(c.isdigit() for c in lower[:10]):
                return line.strip()

        return ""

    def extract_all(self, pdf_path: str, paper_id: str) -> List[ExtractedTable]:
        """Main extraction method."""
        tables = self.extract_tables_pdfplumber(pdf_path, paper_id)

        if tables:
            console.print(f"  [green]✓[/] Extracted {len(tables)} tables")
        else:
            console.print(f"  [dim]No tables found[/]")

        table_meta = {
            "paper_id": paper_id,
            "tables": [
                {
                    "table_id": t.table_id,
                    "page_number": t.page_number,
                    "caption": t.caption,
                    "num_rows": len(t.rows),
                    "num_cols": len(t.headers),
                    "headers": t.headers,
                    "csv_path": t.csv_path,
                    "markdown": t.markdown,
                }
                for t in tables
            ],
        }
        save_json(table_meta, str(self.output_dir / f"{paper_id}_tables.json"))

        return tables