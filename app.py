#!/usr/bin/env python3
"""
app.py
Gradio web UI for the multi-modal RAG system.
Works on any Python version, zero dependency conflicts.

Usage:
    python app.py
"""

import os
import json
import gradio as gr


# ─── Load pipeline once ─────────────────────────────────────────────
pipeline = None


def get_pipeline():
    global pipeline
    if pipeline is None:
        from src.rag_pipeline import RAGPipeline
        pipeline = RAGPipeline()
    return pipeline


def get_stats_text():
    """Get vector store stats as text."""
    try:
        p = get_pipeline()
        stats = p.vector_store.get_stats()
        return (
            f"📊 **Vector Store:** "
            f"{stats['text_chunks']} text chunks, "
            f"{stats['images']} images, "
            f"{stats['tables']} tables"
        )
    except Exception as e:
        return f"❌ Error loading pipeline: {e}\n\nMake sure `ollama serve` is running!"


def search(query, n_text, n_images, n_tables, analyze_figs):
    """Run a query and return formatted results."""
    if not query or not query.strip():
        return "⚠️ Please enter a query.", "", [], ""

    try:
        p = get_pipeline()

        result = p.query(
            question=query.strip(),
            n_text_results=int(n_text),
            n_image_results=int(n_images),
            n_table_results=int(n_tables),
            analyze_figures=analyze_figs,
        )

        # ── Format answer ────────────────────────────────────────
        rs = result["retrieval_stats"]
        answer = (
            f"## 💡 Answer\n\n"
            f"{result['answer']}\n\n"
            f"---\n"
            f"*Retrieved: {rs['text_retrieved']} texts, "
            f"{rs['images_retrieved']} images, "
            f"{rs['tables_retrieved']} tables, "
            f"{rs['figures_analyzed']} figures analyzed*"
        )

        # ── Format sources ───────────────────────────────────────
        details_parts = []

        # Text sources
        if result["text_sources"]:
            details_parts.append("## 📄 Text Sources\n")
            for i, src in enumerate(result["text_sources"]):
                title = src["metadata"].get("title", "Unknown")
                section = src["metadata"].get("section", "")
                page = src["metadata"].get("page_number", "?")
                details_parts.append(
                    f"### Source {i+1}\n"
                    f"**Paper:** {title}\n\n"
                    f"**Section:** {section} | **Page:** {page} | "
                    f"**Score:** {src['score']}\n\n"
                    f"```\n{src['content']}\n```\n"
                )

        # Figure analyses
        if result["image_sources"]:
            details_parts.append("\n## 🖼️ Figure Analyses\n")
            for i, src in enumerate(result["image_sources"]):
                caption = src.get("caption", "")
                analysis = src.get("analysis", "")
                details_parts.append(
                    f"### Figure {i+1}\n"
                    f"**Score:** {src['score']}\n\n"
                )
                if caption:
                    details_parts.append(f"**Caption:** {caption}\n\n")
                if analysis:
                    details_parts.append(f"**LLaVA Analysis:**\n\n{analysis}\n\n")
                details_parts.append("---\n")

        # Table sources
        if result["table_sources"]:
            details_parts.append("\n## 📊 Tables\n")
            for i, src in enumerate(result["table_sources"]):
                cap = src["metadata"].get("caption", "")
                label = f" — {cap}" if cap else ""
                details_parts.append(
                    f"### Table {i+1}{label}\n"
                    f"**Score:** {src['score']}\n\n"
                    f"{src['content']}\n\n---\n"
                )

        details = "\n".join(details_parts)

        # ── Collect images for gallery ───────────────────────────
        image_list = []
        for src in result["image_sources"]:
            img_path = src["image_path"]
            if os.path.exists(img_path):
                image_list.append(img_path)

        # ── Raw JSON ─────────────────────────────────────────────
        raw_json = json.dumps(result, indent=2, default=str)

        return answer, details, image_list, raw_json

    except Exception as e:
        import traceback
        error_msg = (
            f"❌ **Error:** {e}\n\n"
            f"```\n{traceback.format_exc()}\n```"
        )
        return error_msg, "", [], ""


# ─── Build the Gradio UI ────────────────────────────────────────────

with gr.Blocks(
    title="📚 Multi-Modal Paper RAG",
    theme=gr.themes.Soft(),
) as app:

    gr.Markdown(
        "# 📚 Multi-Modal RAG over Scientific Papers\n\n"
        "Ask questions about your papers — retrieves **text**, **figures**, and **tables**.\n\n"
        "*Powered by CLIP + LLaVA — 100% local, zero API cost*"
    )

    # Stats
    stats_md = gr.Markdown(get_stats_text())

    # Query input
    with gr.Row():
        with gr.Column(scale=5):
            query_input = gr.Textbox(
                label="🔍 Ask a question",
                placeholder="Show me papers with phase diagrams of supercooled liquids",
                lines=2,
            )
        with gr.Column(scale=1, min_width=120):
            search_btn = gr.Button("🔎 Search", variant="primary")

    # Example queries
    gr.Examples(
        examples=[
            ["What is the main research question and key contribution of this paper?"],
            ["Show me phase diagrams and describe what phases are present"],
            ["What are the most important quantitative results?"],
            ["What methods and techniques are used?"],
            ["What numerical data is presented in the tables?"],
            ["What future work do the authors suggest?"],
        ],
        inputs=query_input,
        label="💡 Example Queries (click to use)",
    )

    # Settings
    with gr.Accordion("⚙️ Retrieval Settings", open=False):
        with gr.Row():
            n_text = gr.Slider(1, 10, value=5, step=1, label="Text results")
            n_images = gr.Slider(0, 5, value=3, step=1, label="Image results")
            n_tables = gr.Slider(0, 5, value=2, step=1, label="Table results")
            analyze_figs = gr.Checkbox(value=True, label="Analyze figures (LLaVA)")

    # Results
    answer_output = gr.Markdown(label="Answer")

    with gr.Tabs():
        with gr.TabItem("📄 Sources & Analysis"):
            details_output = gr.Markdown()

        with gr.TabItem("🖼️ Retrieved Figures"):
            gallery_output = gr.Gallery(
                label="Retrieved Figures",
                columns=3,
                height="auto",
            )

        with gr.TabItem("🔧 Raw JSON"):
            json_output = gr.Code(language="json", label="Full Result")

    # Wire up search
    search_btn.click(
        fn=search,
        inputs=[query_input, n_text, n_images, n_tables, analyze_figs],
        outputs=[answer_output, details_output, gallery_output, json_output],
    )

    query_input.submit(
        fn=search,
        inputs=[query_input, n_text, n_images, n_tables, analyze_figs],
        outputs=[answer_output, details_output, gallery_output, json_output],
    )


# ─── Launch ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🚀 Starting Multi-Modal RAG UI...")
    print("   Open http://localhost:7860 in your browser\n")

    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )