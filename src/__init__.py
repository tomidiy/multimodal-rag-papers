"""
src — Multi-Modal RAG over Scientific Papers

Modules:
    pdf_parser       — PDF parsing with PyMuPDF (text, images, metadata)
    table_extractor  — Table extraction with pdfplumber + PyMuPDF fallback
    image_embedder   — CLIP image embeddings for visual search
    text_embedder    — Sentence-transformer text embeddings
    vector_store     — ChromaDB vector store (text, image, table collections)
    retriever        — Multi-modal ranked retrieval
    llm              — Ollama wrapper for text generation + vision (LLaVA)
    figure_analyzer  — Scientific figure analysis via LLaVA
    rag_pipeline     — Main RAG orchestrator with phased memory management
    utils            — Shared utility functions
"""

__version__ = "1.0.0"