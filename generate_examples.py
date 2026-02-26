#!/usr/bin/env python3
"""
generate_examples.py
Generates example outputs to include in the repo.
"""

import json
import os
from datetime import datetime
from pathlib import Path

from src.rag_pipeline import RAGPipeline


def main():
    output_dir = Path("examples")
    output_dir.mkdir(exist_ok=True)

    pipeline = RAGPipeline()

    stats = pipeline.vector_store.get_stats()
    if sum(stats.values()) == 0:
        print("No data! Run: python ingest.py first")
        return

    queries = [
        "What is the main research question and key contribution of this paper?",
        "What methods and techniques are used?",
        "Show me phase diagrams and describe what phases are present.",
        "What are the key quantitative results?",
        "What future work do the authors suggest?",
    ]

    all_results = []

    for query in queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print('='*60)

        result = pipeline.query(
            question=query,
            n_text_results=3,
            n_image_results=2,
            n_table_results=1,
            analyze_figures=True,
        )

        # Save individual result
        safe_name = query[:50].replace(" ", "_").replace("?", "").lower()
        with open(output_dir / f"{safe_name}.json", "w") as f:
            json.dump(result, f, indent=2, default=str)

        all_results.append({
            "query": query,
            "answer": result["answer"],
            "sources": result["retrieval_stats"],
        })

    # Save summary
    with open(output_dir / "example_results_summary.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    # Generate a markdown showcase
    with open(output_dir / "SHOWCASE.md", "w") as f:
        f.write("# Example Outputs\n\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n\n")

        for r in all_results:
            f.write(f"## Query: {r['query']}\n\n")
            f.write(f"**Retrieved:** {r['sources']['text_retrieved']} texts, ")
            f.write(f"{r['sources']['images_retrieved']} images, ")
            f.write(f"{r['sources']['tables_retrieved']} tables\n\n")
            f.write(f"### Answer\n\n{r['answer']}\n\n")
            f.write("---\n\n")

    print(f"\nExamples saved to {output_dir}/")



if __name__ == "__main__":
    main()