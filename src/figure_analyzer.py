"""
src/figure_analyzer.py
Figure analysis using Ollama's LLaVA model.
Replaces GPT-4V — fully local, zero cost.
"""

import os
from typing import List, Optional
from rich.console import Console

from src.llm import OllamaVision

console = Console()


class FigureAnalyzer:
    """
    Analyzes scientific figures using LLaVA via Ollama.
    Provides detailed descriptions, extracts key information,
    and answers questions about figures.
    """

    def __init__(self, vision_model: Optional[OllamaVision] = None):
        self.vision = vision_model or OllamaVision()
        console.print("[bold]Figure analyzer initialized (LLaVA via Ollama)[/]")

    def analyze_figure(
        self,
        image_path: str,
        query: Optional[str] = None,
        caption: str = "",
        surrounding_text: str = "",
    ) -> str:
        """
        Analyze a single figure.

        Args:
            image_path: Path to the figure image
            query: Optional specific question about the figure
            caption: Extracted caption
            surrounding_text: Text context from the paper

        Returns:
            Detailed analysis of the figure
        """
        if not os.path.exists(image_path):
            return f"Error: Image not found at {image_path}"

        prompt = self._build_analysis_prompt(query, caption, surrounding_text)

        return self.vision.analyze_image(
            image_path=image_path,
            prompt=prompt,
            temperature=0.2,
            max_tokens=1024,
        )

    def analyze_multiple_figures(
        self,
        image_paths: List[str],
        query: str,
        captions: Optional[List[str]] = None,
    ) -> str:
        """Analyze and compare multiple figures."""
        if not image_paths:
            return "No images to analyze."

        return self.vision.analyze_multiple_images(
            image_paths=image_paths,
            prompt=query,
            temperature=0.2,
            max_tokens=2048,
        )

    def describe_figure(self, image_path: str) -> str:
        """
        Generate a short description of a figure.
        Used for enriching image metadata during ingestion.
        """
        if not os.path.exists(image_path):
            return ""

        prompt = (
            "Describe this scientific figure in 2-3 sentences. "
            "Focus on: chart type, what it shows, key data/trends. "
            "Be concise and factual."
        )

        return self.vision.analyze_image(
            image_path=image_path,
            prompt=prompt,
            temperature=0.1,
            max_tokens=150,
        )

    def _build_analysis_prompt(
        self,
        query: Optional[str],
        caption: str,
        surrounding_text: str,
    ) -> str:
        """Build the analysis prompt for a single figure."""
        parts = [
            "You are a scientific figure analysis expert specializing in "
            "physics, materials science, and related fields.\n"
        ]

        if query:
            parts.append(f"User's query: {query}\n")

        parts.append("Please analyze this scientific figure. Provide:")
        parts.append("1. What type of figure/chart/diagram this is")
        parts.append("2. Description of axes, labels, and data shown")
        parts.append("3. Key trends, patterns, or findings visible")
        parts.append(
            "4. If it's a phase diagram: identify phases, "
            "boundaries, and critical points"
        )
        parts.append("5. Relevance to the query (if provided)")

        if caption:
            parts.append(f"\nFigure caption: {caption}")

        if surrounding_text:
            parts.append(f"\nContext from paper: {surrounding_text[:300]}")

        return "\n".join(parts)