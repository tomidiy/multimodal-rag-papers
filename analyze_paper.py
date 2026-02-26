#!/usr/bin/env python3
"""
analyze_paper.py — FIXED for your setup (phi3:latest + llava:7b)
"""

import json
import sys
from datetime import datetime
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown

console = Console()


def run_deep_analysis():
    console.print(
        "\n[bold magenta]"
        "╔═══════════════════════════════════════════════════╗\n"
        "║  Deep Paper Analysis — Multi-Modal RAG            ║\n"
        "║  100% Local (phi3 + llava:7b + CLIP)             ║\n"
        "╚═══════════════════════════════════════════════════╝"
        "[/]\n"
    )

    from src.rag_pipeline import RAGPipeline
    pipeline = RAGPipeline(lazy_load_vision=False)

    stats = pipeline.vector_store.get_stats()
    total = sum(stats.values())
    if total == 0:
        console.print("[red]No data ingested! Run: python ingest.py[/]")
        return

    console.print(f"[green]Vector store:[/] {stats}\n")

    # ─── Define analysis queries ──────────────────────────────────
    # n_images=0 means skip image retrieval entirely (no ChromaDB error)
    # n_images=3 means retrieve and optionally analyze figures
    analysis_queries = [
        {
            "category": "📋 Overview",
            "query": "What is the main research question and key contribution of this paper?",
            "analyze_figures": False,
            "n_images": 0,
            "n_text": 5,
            "n_tables": 2,
        },
        {
            "category": "📋 Overview",
            "query": "What are the main methods and techniques used in this paper?",
            "analyze_figures": False,
            "n_images": 0,
            "n_text": 5,
            "n_tables": 2,
        },
        {
            "category": "📋 Overview",
            "query": "Summarize the key results and conclusions of this paper.",
            "analyze_figures": False,
            "n_images": 0,
            "n_text": 5,
            "n_tables": 2,
        },
        {
            "category": "🖼️ Figures",
            "query": "Show me all phase diagrams and describe what phases are present.",
            "analyze_figures": True,
            "n_images": 3,
            "n_text": 3,
            "n_tables": 1,
        },
        {
            "category": "🖼️ Figures",
            "query": "What do the main plots and graphs show? Describe the trends.",
            "analyze_figures": True,
            "n_images": 3,
            "n_text": 3,
            "n_tables": 1,
        },
        {
            "category": "🖼️ Figures",
            "query": "Are there any schematic diagrams showing the experimental setup or theoretical framework?",
            "analyze_figures": True,
            "n_images": 3,
            "n_text": 3,
            "n_tables": 0,
        },
        {
            "category": "📊 Data",
            "query": "What numerical data is presented in the tables? Summarize key values.",
            "analyze_figures": False,
            "n_images": 0,
            "n_text": 3,
            "n_tables": 3,
        },
        {
            "category": "📊 Data",
            "query": "What are the most important quantitative results reported?",
            "analyze_figures": False,
            "n_images": 0,
            "n_text": 5,
            "n_tables": 3,
        },
        {
            "category": "🔬 Physics",
            "query": "What physical models or theories are discussed or proposed?",
            "analyze_figures": False,
            "n_images": 0,
            "n_text": 5,
            "n_tables": 1,
        },
        {
            "category": "🔬 Physics",
            "query": "Are there any phase transitions, critical points, or order parameters discussed?",
            "analyze_figures": True,
            "n_images": 3,
            "n_text": 5,
            "n_tables": 2,
        },
        {
            "category": "🔬 Physics",
            "query": "What approximations or assumptions are made in the analysis?",
            "analyze_figures": False,
            "n_images": 0,
            "n_text": 5,
            "n_tables": 0,
        },
        {
            "category": "🤔 Critical",
            "query": "What are the limitations mentioned by the authors?",
            "analyze_figures": False,
            "n_images": 0,
            "n_text": 5,
            "n_tables": 0,
        },
        {
            "category": "🤔 Critical",
            "query": "What future work or open questions does the paper suggest?",
            "analyze_figures": False,
            "n_images": 0,
            "n_text": 5,
            "n_tables": 0,
        },
    ]

    all_results = []
    total_queries = len(analysis_queries)

    for i, q in enumerate(analysis_queries):
        console.print(
            f"\n[bold cyan]"
            f"{'═' * 60}\n"
            f"  [{i+1}/{total_queries}] {q['category']}\n"
            f"  Query: {q['query']}\n"
            f"{'═' * 60}"
            f"[/]"
        )

        try:
            result = pipeline.query(
                question=q["query"],
                n_text_results=q["n_text"],
                n_image_results=q["n_images"],
                n_table_results=q["n_tables"],
                analyze_figures=q["analyze_figures"],
            )

            console.print(
                Panel(
                    Markdown(result["answer"]),
                    title=f"[bold green]{q['category']} — Answer[/]",
                    border_style="green",
                )
            )

            if result.get("image_sources"):
                console.print(f"\n  [bold blue]Retrieved {len(result['image_sources'])} figures:[/]")
                for j, img in enumerate(result["image_sources"]):
                    console.print(f"    Figure {j+1}: {img['image_path']} (score: {img['score']})")
                    if img.get("analysis") and not img["analysis"].startswith("Error"):
                        console.print(f"    [dim]{img['analysis'][:150]}...[/]")

            all_results.append({
                "category": q["category"],
                "query": q["query"],
                "answer": result["answer"],
                "sources": {
                    "text": len(result.get("text_sources", [])),
                    "images": len(result.get("image_sources", [])),
                    "tables": len(result.get("table_sources", [])),
                },
            })

        except Exception as e:
            console.print(f"[red]Query failed: {e}[/]")
            import traceback
            traceback.print_exc()
            all_results.append({
                "category": q["category"],
                "query": q["query"],
                "error": str(e),
            })

    # ─── Save report ──────────────────────────────────────────────
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = f"analysis_report_{timestamp}.json"
    with open(output_file, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    console.print(f"\n[bold green]✓ Analysis saved to: {output_file}[/]")

    # ─── Generate summary ─────────────────────────────────────────
    generate_summary(pipeline, all_results, timestamp)


def generate_summary(pipeline, all_results, timestamp):
    console.print("\n[bold magenta]Generating comprehensive summary...[/]\n")

    answers_text = ""
    for r in all_results:
        if "answer" in r:
            answers_text += f"\n## {r['category']}: {r['query']}\n{r['answer']}\n"

    summary = pipeline.llm.generate(
        prompt=(
            "Based on these analyses of a scientific paper, write a summary:\n\n"
            "Include: 1) Overview 2) Key contributions 3) Methods "
            "4) Main results 5) Limitations 6) Future directions\n\n"
            f"{answers_text[:5000]}"
        ),
        system_prompt="You are a senior scientist writing a concise paper review.",
        temperature=0.3,
        max_tokens=2000,
    )

    console.print(
        Panel(
            Markdown(summary),
            title="[bold magenta]📝 Paper Summary[/]",
            border_style="magenta",
        )
    )

    summary_file = f"paper_summary_{timestamp}.md"
    with open(summary_file, "w") as f:
        f.write(f"# Paper Analysis Summary\n\nGenerated: {timestamp}\n\n{summary}")
    console.print(f"[bold green]✓ Summary saved to: {summary_file}[/]")


if __name__ == "__main__":
    run_deep_analysis()