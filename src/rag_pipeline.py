"""
src/rag_pipeline.py
Main RAG orchestrator that ties everything together.
Handles both the ingestion pipeline and the query pipeline.
All local via Ollama — zero API cost.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from rich.console import Console
from tqdm import tqdm

from src.pdf_parser import PDFParser, ParsedPaper
from src.table_extractor import TableExtractor, ExtractedTable
from src.text_embedder import TextEmbedder
from src.image_embedder import ImageEmbedder
from src.vector_store import VectorStore
from src.retriever import MultiModalRetriever, RetrievalResponse, RetrievalResult
from src.figure_analyzer import FigureAnalyzer
from src.llm import OllamaLLM, OllamaVision
from src.utils import get_env

console = Console()


class RAGPipeline:
    """
    Complete multi-modal RAG pipeline for scientific papers.

    Ingestion: PDF → Parse → Extract tables → Embed → Store in ChromaDB
    Query:     Question → Retrieve (text + images + tables)
               → Analyze figures with LLaVA → Generate answer with Llama
    """

    def __init__(self, lazy_load_vision: bool = True):
        """
        Initialize the RAG pipeline.

        Args:
            lazy_load_vision: If True, defer loading the vision model
                              until a query actually needs figure analysis.
                              Saves RAM during ingestion.
        """
        console.print(
            "\n[bold magenta]"
            "═══════════════════════════════════════════════\n"
            "  Multi-Modal RAG Pipeline (Fully Local)      \n"
            "═══════════════════════════════════════════════"
            "[/]\n"
        )

        # --- Ingestion components ---
        self.pdf_parser = PDFParser(
            chunk_size=int(get_env("CHUNK_SIZE", "1000")),
            chunk_overlap=int(get_env("CHUNK_OVERLAP", "200")),
        )
        self.table_extractor = TableExtractor()

        # --- Embedding models (loaded immediately — needed for both ingest & query) ---
        self.text_embedder = TextEmbedder()
        self.image_embedder = ImageEmbedder()

        # --- Vector store ---
        self.vector_store = VectorStore()

        # --- Retriever ---
        self.retriever = MultiModalRetriever(
            text_embedder=self.text_embedder,
            image_embedder=self.image_embedder,
            vector_store=self.vector_store,
        )

        # --- LLM and Vision (lazy or eager) ---
        self._llm: Optional[OllamaLLM] = None
        self._vision: Optional[OllamaVision] = None
        self._figure_analyzer: Optional[FigureAnalyzer] = None

        if not lazy_load_vision:
            self._load_llm_models()

        console.print("[bold green]Pipeline initialized successfully![/]\n")

    def _load_llm_models(self):
        """Load Ollama LLM and Vision models."""
        if self._llm is None:
            self._llm = OllamaLLM()
        if self._vision is None:
            self._vision = OllamaVision()
            self._figure_analyzer = FigureAnalyzer(vision_model=self._vision)

    @property
    def llm(self) -> OllamaLLM:
        if self._llm is None:
            self._llm = OllamaLLM()
        return self._llm

    @property
    def figure_analyzer(self) -> FigureAnalyzer:
        if self._figure_analyzer is None:
            if self._vision is None:
                self._vision = OllamaVision()
            self._figure_analyzer = FigureAnalyzer(vision_model=self._vision)
        return self._figure_analyzer

    # =========================================================================
    # INGESTION PIPELINE
    # =========================================================================

    def ingest_papers(
        self,
        pdf_dir: str = "data/papers",
        describe_figures: bool = False,
    ) -> Dict[str, Any]:
        """
        Full ingestion pipeline: Parse PDFs → Extract tables → Embed → Store.

        Args:
            pdf_dir: Directory containing PDF files
            describe_figures: If True, use LLaVA to generate descriptions
                              for each figure during ingestion. Slower but
                              improves retrieval quality.

        Returns:
            Dictionary with ingestion statistics
        """
        console.print(
            f"[bold cyan]Starting ingestion from:[/] {pdf_dir}\n"
        )

        stats = {
            "papers_processed": 0,
            "text_chunks_added": 0,
            "images_added": 0,
            "tables_added": 0,
            "errors": [],
        }

        # Step 1: Parse all PDFs
        papers = self.pdf_parser.parse_directory(pdf_dir)

        if not papers:
            console.print("[yellow]No papers to ingest.[/]")
            return stats

        # Step 2: Process each paper
        for paper in tqdm(papers, desc="Ingesting papers"):
            try:
                self._ingest_single_paper(paper, describe_figures, stats)
                stats["papers_processed"] += 1
            except Exception as e:
                error_msg = f"Error ingesting {paper.filename}: {e}"
                console.print(f"[red]{error_msg}[/]")
                stats["errors"].append(error_msg)

        # Print summary
        console.print(f"\n[bold green]═══ Ingestion Complete ═══[/]")
        console.print(f"  Papers processed:  {stats['papers_processed']}")
        console.print(f"  Text chunks added: {stats['text_chunks_added']}")
        console.print(f"  Images added:      {stats['images_added']}")
        console.print(f"  Tables added:      {stats['tables_added']}")
        if stats["errors"]:
            console.print(f"  Errors:            {len(stats['errors'])}")

        return stats

    def _ingest_single_paper(
        self,
        paper: ParsedPaper,
        describe_figures: bool,
        stats: Dict,
    ) -> None:
        """Ingest a single parsed paper into the vector store."""
        console.print(f"\n[bold]Ingesting:[/] {paper.filename} ({paper.paper_id})")

        # --- Embed and store text chunks ---
        if paper.text_chunks:
            texts = [chunk.text for chunk in paper.text_chunks]
            embeddings = self.text_embedder.embed_batch(texts, show_progress=False)

            ids = [
                f"{paper.paper_id}_text_{chunk.chunk_index}"
                for chunk in paper.text_chunks
            ]
            metadatas = [
                {
                    "paper_id": paper.paper_id,
                    "filename": paper.filename,
                    "title": paper.title,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "section": chunk.section,
                }
                for chunk in paper.text_chunks
            ]

            self.vector_store.add_text_chunks(
                ids=ids,
                embeddings=embeddings.tolist(),
                documents=texts,
                metadatas=metadatas,
            )
            stats["text_chunks_added"] += len(ids)

        # --- Extract and store tables ---
        tables = self.table_extractor.extract_all(paper.filepath, paper.paper_id)

        if tables:
            table_texts = [t.markdown for t in tables]
            table_embeddings = self.text_embedder.embed_batch(
                table_texts, show_progress=False
            )

            table_ids = [t.table_id for t in tables]
            table_metadatas = [
                {
                    "paper_id": paper.paper_id,
                    "filename": paper.filename,
                    "title": paper.title,
                    "page_number": t.page_number,
                    "caption": t.caption,
                    "csv_path": t.csv_path,
                    "num_rows": len(t.rows),
                    "num_cols": len(t.headers),
                }
                for t in tables
            ]

            self.vector_store.add_tables(
                ids=table_ids,
                embeddings=table_embeddings.tolist(),
                documents=table_texts,
                metadatas=table_metadatas,
            )
            stats["tables_added"] += len(table_ids)

        # --- Embed and store images ---
        if paper.images:
            image_paths = [img.image_path for img in paper.images]
            image_embeddings = self.image_embedder.embed_images_batch(image_paths)

            # Optionally generate descriptions with LLaVA
            descriptions = []
            if describe_figures:
                console.print("  [dim]Generating figure descriptions with LLaVA...[/]")
                for img in paper.images:
                    desc = self.figure_analyzer.describe_figure(img.image_path)
                    descriptions.append(desc)
            else:
                descriptions = [img.caption for img in paper.images]

            image_ids = [
                f"{paper.paper_id}_img_p{img.page_number}_{img.image_index}"
                for img in paper.images
            ]
            image_metadatas = [
                {
                    "paper_id": paper.paper_id,
                    "filename": paper.filename,
                    "title": paper.title,
                    "image_path": img.image_path,
                    "page_number": img.page_number,
                    "width": img.width,
                    "height": img.height,
                    "caption": img.caption,
                    "description": descriptions[i] if i < len(descriptions) else "",
                    "surrounding_text": img.surrounding_text[:200],
                }
                for i, img in enumerate(paper.images)
            ]

            self.vector_store.add_images(
                ids=image_ids,
                embeddings=image_embeddings.tolist(),
                metadatas=image_metadatas,
            )
            stats["images_added"] += len(image_ids)

    # =========================================================================
    # QUERY PIPELINE
    # =========================================================================

    def query(
        self,
        question: str,
        n_text_results: int = 5,
        n_image_results: int = 3,
        n_table_results: int = 2,
        analyze_figures: bool = True,
    ) -> Dict[str, Any]:
        """
        Full query pipeline:
        1. Retrieve relevant text, images, and tables
        2. Optionally analyze retrieved figures with LLaVA
        3. Generate a comprehensive answer with Llama

        Args:
            question: Natural language query
            n_text_results: Number of text chunks to retrieve
            n_image_results: Number of images to retrieve
            n_table_results: Number of tables to retrieve
            analyze_figures: Whether to analyze retrieved figures with LLaVA

        Returns:
            Dictionary containing the answer, sources, and figure analyses
        """
        console.print(
            f"\n[bold cyan]═══ Processing Query ═══[/]\n"
            f"[bold]{question}[/]\n"
        )

        # Step 1: Multi-modal retrieval
        retrieval = self.retriever.retrieve(
            query=question,
            n_text_results=n_text_results,
            n_image_results=n_image_results,
            n_table_results=n_table_results,
        )

        # Step 2: Analyze figures if requested
        figure_analyses = []
        if analyze_figures and retrieval.image_results:
            console.print("\n[bold]Analyzing retrieved figures with LLaVA...[/]")
            figure_analyses = self._analyze_retrieved_figures(
                retrieval.image_results, question
            )

        # Step 3: Build context and generate answer
        context = self._build_context(retrieval, figure_analyses)
        answer = self._generate_answer(question, context)

        # Step 4: Package results
        result = {
            "question": question,
            "answer": answer,
            "text_sources": [
                {
                    "content": r.content[:300],
                    "paper_id": r.paper_id,
                    "score": round(r.score, 4),
                    "metadata": r.metadata,
                }
                for r in retrieval.text_results
            ],
            "image_sources": [
                {
                    "image_path": r.content,
                    "paper_id": r.paper_id,
                    "score": round(r.score, 4),
                    "caption": r.metadata.get("caption", ""),
                    "analysis": (
                        figure_analyses[i]
                        if i < len(figure_analyses) else ""
                    ),
                    "metadata": r.metadata,
                }
                for i, r in enumerate(retrieval.image_results)
            ],
            "table_sources": [
                {
                    "content": r.content[:500],
                    "paper_id": r.paper_id,
                    "score": round(r.score, 4),
                    "metadata": r.metadata,
                }
                for r in retrieval.table_results
            ],
            "retrieval_stats": {
                "text_retrieved": len(retrieval.text_results),
                "images_retrieved": len(retrieval.image_results),
                "tables_retrieved": len(retrieval.table_results),
                "figures_analyzed": len(figure_analyses),
            },
        }

        console.print(f"\n[bold green]═══ Answer ═══[/]\n{answer}\n")

        return result

    def _analyze_retrieved_figures(
        self,
        image_results: List[RetrievalResult],
        query: str,
    ) -> List[str]:
        """Analyze each retrieved figure with LLaVA."""
        analyses = []

        for i, result in enumerate(image_results):
            image_path = result.content
            caption = result.metadata.get("caption", "")

            console.print(
                f"  Analyzing figure {i+1}/{len(image_results)}: "
                f"{os.path.basename(image_path)}"
            )

            analysis = self.figure_analyzer.analyze_figure(
                image_path=image_path,
                query=query,
                caption=caption,
                surrounding_text=result.metadata.get("surrounding_text", ""),
            )
            analyses.append(analysis)

        return analyses

    def _build_context(
        self,
        retrieval: RetrievalResponse,
        figure_analyses: List[str],
    ) -> str:
        """Build the context string from all retrieved information."""
        context_parts = []

        # Add text context
        if retrieval.text_results:
            context_parts.append("=== RELEVANT TEXT FROM PAPERS ===\n")
            for i, result in enumerate(retrieval.text_results):
                paper_info = result.metadata.get("title", result.paper_id)
                context_parts.append(
                    f"[Source {i+1} - {paper_info}]:\n{result.content}\n"
                )

        # Add table context
        if retrieval.table_results:
            context_parts.append("\n=== RELEVANT TABLES ===\n")
            for i, result in enumerate(retrieval.table_results):
                caption = result.metadata.get("caption", "")
                context_parts.append(
                    f"[Table {i+1}]{' - ' + caption if caption else ''}:\n"
                    f"{result.content}\n"
                )

        # Add figure analysis context
        if figure_analyses:
            context_parts.append("\n=== FIGURE ANALYSES ===\n")
            for i, analysis in enumerate(figure_analyses):
                image_result = retrieval.image_results[i]
                caption = image_result.metadata.get("caption", "")
                context_parts.append(
                    f"[Figure {i+1}]{' - ' + caption if caption else ''}:\n"
                    f"{analysis}\n"
                )

        return "\n".join(context_parts)

    def _generate_answer(self, question: str, context: str) -> str:
        """Generate the final answer using Ollama Llama."""
        system_prompt = (
            "You are a knowledgeable scientific research assistant. "
            "You help researchers find and understand information from "
            "scientific papers. You have access to text excerpts, tables, "
            "and figure analyses from relevant papers.\n\n"
            "Guidelines:\n"
            "- Base your answer on the provided context\n"
            "- Reference specific papers/figures/tables when relevant\n"
            "- If figures contain phase diagrams, describe the phases and boundaries\n"
            "- Acknowledge uncertainty if the context is insufficient\n"
            "- Be precise and scientific in your language"
        )

        prompt = (
            f"Based on the following context retrieved from scientific papers, "
            f"answer the question.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION: {question}\n\n"
            f"Please provide a comprehensive answer based on the retrieved "
            f"information. Reference the specific sources (text excerpts, "
            f"figures, tables) that support your answer."
        )

        return self.llm.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.3,
            max_tokens=2048,
        )

    def get_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics."""
        vs_stats = self.vector_store.get_stats()
        return {
            "vector_store": vs_stats,
            "total_items": sum(vs_stats.values()),
            "llm_model": get_env("OLLAMA_LLM_MODEL", "llama3.1:8b"),
            "vision_model": get_env("OLLAMA_VISION_MODEL", "llava:13b"),
            "clip_model": get_env("CLIP_MODEL", "ViT-B-32"),
            "text_embedding_model": get_env("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        }