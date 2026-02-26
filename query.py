#!/usr/bin/env python3
"""
query.py
CLI interface for querying the multi-modal RAG system.

Usage:
    python query.py "Show me papers with phase diagrams of supercooled liquids"
    python query.py --interactive
    python query.py --no-figures "What methods are used for glass transition analysis?"
"""

import argparse
import sys
import json
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

console = Console()


def display_result(result: dict) -> None:
    """Pretty-print query results."""

    # Answer
    console.print(
        Panel(
            Markdown(result["answer"]),
            title="[bold green]Answer[/]",
            border_style="green",
        )
    )

    # Text sources
    if result["text_sources"]:
        table = Table(title="📄 Text Sources", show_lines=True)
        table.add_column("#", style="bold", width=3)
        table.add_column("Paper", style="cyan", max_width=30)
        table.add_column("Section", style="yellow", width=12)
        table.add_column("Score", style="green", width=8)
        table.add_column("Preview", max_width=60)

        for i, src in enumerate(result["text_sources"]):
            table.add_row(
                str(i + 1),
                src["metadata"].get("title", src["paper_id"])[:30],
                src["metadata"].get("section", ""),
                str(src["score"]),
                src["content"][:60] + "...",
            )
        console.print(table)

    # Image sources
    if result["image_sources"]:
        table = Table(title="🖼️  Image Sources", show_lines=True)
        table.add_column("#", style="bold", width=3)
        table.add_column("Image Path", style="cyan", max_width=40)
        table.add_column("Score", style="green", width=8)
        table.add_column("Caption", max_width=40)

        for i, src in enumerate(result["image_sources"]):
            table.add_row(
                str(i + 1),
                src["image_path"],
                str(src["score"]),
                src["caption"][:40] if src["caption"] else "(no caption)",
            )
        console.print(table)

        # Show figure analyses
        for i, src in enumerate(result["image_sources"]):
            if src.get("analysis"):
                console.print(
                    Panel(
                        src["analysis"],
                        title=f"[bold blue]Figure {i+1} Analysis[/]",
                        border_style="blue",
                    )
                )

    # Table sources
    if result["table_sources"]:
        table = Table(title="📊 Table Sources", show_lines=True)
        table.add_column("#", style="bold", width=3)
        table.add_column("Paper", style="cyan", max_width=30)
        table.add_column("Score", style="green", width=8)
        table.add_column("Preview", max_width=60)

        for i, src in enumerate(result["table_sources"]):
            table.add_row(
                str(i + 1),
                src["metadata"].get("title", src["paper_id"])[:30],
                str(src["score"]),
                src["content"][:60] + "...",
            )
        console.print(table)

    # Stats
    stats = result["retrieval_stats"]
    console.print(
        f"\n[dim]Retrieved: {stats['text_retrieved']} texts, "
        f"{stats['images_retrieved']} images, "
        f"{stats['tables_retrieved']} tables, "
        f"{stats['figures_analyzed']} figures analyzed[/]"
    )


def interactive_mode(pipeline):
    """Run interactive query loop."""
    console.print(
        "\n[bold cyan]Interactive Mode[/] — Type your questions below."
        "\nType 'quit', 'exit', or 'q' to stop."
        "\nType 'stats' to see vector store stats."
        "\nType 'nofig: <query>' to skip figure analysis.\n"
    )

    while True:
        try:
            question = console.input("[bold blue]Query>[/] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Goodbye![/]")
            break

        if not question:
            continue

        if question.lower() in ("quit", "exit", "q"):
            console.print("[yellow]Goodbye![/]")
            break

        if question.lower() == "stats":
            stats = pipeline.get_stats()
            for k, v in stats.items():
                console.print(f"  {k}: {v}")
            continue

        # Check for nofig prefix
        analyze_figures = True
        if question.lower().startswith("nofig:"):
            analyze_figures = False
            question = question[6:].strip()

        result = pipeline.query(
            question=question,
            analyze_figures=analyze_figures,
        )
        display_result(result)
        console.print()


def main():
    parser = argparse.ArgumentParser(
        description="Query the multi-modal RAG system."
    )
    parser.add_argument(
        "question",
        nargs="?",
        type=str,
        help="Question to ask (omit for interactive mode).",
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Run in interactive mode.",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip figure analysis with LLaVA (faster).",
    )
    parser.add_argument(
        "--n-text", type=int, default=5,
        help="Number of text results (default: 5).",
    )
    parser.add_argument(
        "--n-images", type=int, default=3,
        help="Number of image results (default: 3).",
    )
    parser.add_argument(
        "--n-tables", type=int, default=2,
        help="Number of table results (default: 2).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON result.",
    )

    args = parser.parse_args()

    console.print(
        "\n[bold magenta]"
        "╔═══════════════════════════════════════════╗\n"
        "║  Multi-Modal RAG - Query Interface        ║\n"
        "║  (Fully Local with Ollama)                ║\n"
        "╚═══════════════════════════════════════════╝"
        "[/]\n"
    )

    from src.rag_pipeline import RAGPipeline

    pipeline = RAGPipeline(lazy_load_vision=args.no_figures)

    # Check if vector store has data
    stats = pipeline.vector_store.get_stats()
    total = sum(stats.values())
    if total == 0:
        console.print(
            "[red]Vector store is empty! Run ingestion first:[/]\n"
            "  python ingest.py --pdf-dir data/papers/"
        )
        return 1

    console.print(f"[dim]Vector store: {stats}[/]\n")

    # Interactive or single-query mode
    if args.interactive or args.question is None:
        interactive_mode(pipeline)
    else:
        result = pipeline.query(
            question=args.question,
            n_text_results=args.n_text,
            n_image_results=args.n_images,
            n_table_results=args.n_tables,
            analyze_figures=not args.no_figures,
        )

        if args.json:
            print(json.dumps(result, indent=2, default=str))
        else:
            display_result(result)

    return 0


if __name__ == "__main__":
    sys.exit(main())