#!/usr/bin/env python3
"""
ingest.py
Script to ingest PDF papers into the RAG system.

Usage:
    python ingest.py                          # Ingest from data/papers/
    python ingest.py --pdf-dir /path/to/pdfs  # Custom directory
    python ingest.py --describe-figures        # Use LLaVA for figure descriptions
    python ingest.py --clear                   # Clear existing data first
"""

import argparse
import sys
from rich.console import Console

console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="Ingest scientific papers into the multi-modal RAG system."
    )
    parser.add_argument(
        "--pdf-dir",
        type=str,
        default="data/papers",
        help="Directory containing PDF files (default: data/papers/)",
    )
    parser.add_argument(
        "--describe-figures",
        action="store_true",
        help="Use LLaVA to generate figure descriptions during ingestion (slower).",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing vector store before ingestion.",
    )

    args = parser.parse_args()

    console.print(
        "\n[bold magenta]"
        "╔═══════════════════════════════════════════╗\n"
        "║  Multi-Modal RAG - Paper Ingestion        ║\n"
        "║  (Fully Local with Ollama)                ║\n"
        "╚═══════════════════════════════════════════╝"
        "[/]\n"
    )

    # Import after argparse to avoid slow startup on --help
    from src.rag_pipeline import RAGPipeline

    # Initialize pipeline (lazy load vision if not describing figures)
    pipeline = RAGPipeline(lazy_load_vision=not args.describe_figures)

    # Clear if requested
    if args.clear:
        console.print("[yellow]Clearing existing vector store...[/]")
        pipeline.vector_store.clear_all()

    # Run ingestion
    stats = pipeline.ingest_papers(
        pdf_dir=args.pdf_dir,
        describe_figures=args.describe_figures,
    )

    # Final stats
    console.print("\n[bold]Final Vector Store Stats:[/]")
    for key, value in pipeline.vector_store.get_stats().items():
        console.print(f"  {key}: {value}")

    if stats["errors"]:
        console.print(f"\n[red]Errors encountered: {len(stats['errors'])}[/]")
        for err in stats["errors"]:
            console.print(f"  [red]• {err}[/]")

    return 0 if not stats["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())