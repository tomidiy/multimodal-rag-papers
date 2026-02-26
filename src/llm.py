"""
src/llm.py
Ollama LLM wrapper — uses raw HTTP requests for version compatibility.
Models: phi3:latest (text), llava:7b (vision)
"""

import os
import base64
import requests
from typing import Optional, List, Dict, Any
from rich.console import Console

from src.utils import get_env

console = Console()

# ─── Timeout: increase if your Mac is slow on first inference ────────────
REQUEST_TIMEOUT = 600  # 10 minutes — first call loads model into RAM


def check_ollama_running(base_url: str) -> bool:
    """Check if Ollama server is running."""
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=5)
        return resp.status_code == 200
    except Exception:
        return False


def get_available_models(base_url: str) -> List[str]:
    """Get list of available models using raw HTTP (version-safe)."""
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=5)
        data = resp.json()
        models_list = data.get("models", [])
        names = []
        for m in models_list:
            if isinstance(m, dict):
                names.append(m.get("name", ""))
            elif hasattr(m, "name"):
                names.append(m.name)
            else:
                names.append(str(m))
        return names
    except Exception as e:
        console.print(f"[red]Could not fetch models: {e}[/]")
        return []


def find_model(target: str, available: List[str]) -> bool:
    """Check if target model exists in available models (flexible matching)."""
    target_lower = target.lower().strip()
    for name in available:
        name_lower = name.lower().strip()
        if (
            target_lower == name_lower
            or target_lower in name_lower
            or name_lower.startswith(target_lower.split(":")[0])
        ):
            return True
    return False


class OllamaLLM:
    """
    Wrapper around Ollama for text generation.
    Uses phi3:latest on your system.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.model = model or get_env("OLLAMA_LLM_MODEL", "phi3:latest")
        self.base_url = base_url or get_env("OLLAMA_BASE_URL", "http://localhost:11434")
        self._verify_model()

    def _verify_model(self):
        if not check_ollama_running(self.base_url):
            console.print(
                f"[red]✗ Cannot connect to Ollama at {self.base_url}\n"
                f"  Run 'ollama serve' in another terminal![/]"
            )
            return

        available = get_available_models(self.base_url)
        console.print(f"[dim]Available Ollama models: {available}[/]")

        if find_model(self.model, available):
            console.print(f"[green]✓[/] Ollama LLM model ready: {self.model}")
        else:
            console.print(
                f"[red]✗ Model '{self.model}' not found![/]\n"
                f"  Available: {available}\n"
                f"  Fix: Update OLLAMA_LLM_MODEL in .env\n"
                f"  OR run: ollama pull {self.model}"
            )

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        """Generate text response."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                    },
                },
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "No response generated.")

        except requests.exceptions.ConnectionError:
            return "Error: Cannot connect to Ollama. Is 'ollama serve' running?"
        except requests.exceptions.Timeout:
            return "Error: Request timed out. Model may still be loading."
        except Exception as e:
            console.print(f"[red]Ollama generation failed: {e}[/]")
            return f"Error: {str(e)}"


class OllamaVision:
    """
    Wrapper around Ollama for vision tasks using LLaVA.
    Uses llava:7b on your system.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.model = model or get_env("OLLAMA_VISION_MODEL", "llava:7b")
        self.base_url = base_url or get_env("OLLAMA_BASE_URL", "http://localhost:11434")
        self._verify_model()

    def _verify_model(self):
        if not check_ollama_running(self.base_url):
            console.print(
                f"[red]✗ Cannot connect to Ollama at {self.base_url}[/]"
            )
            return

        available = get_available_models(self.base_url)

        if find_model(self.model, available):
            console.print(f"[green]✓[/] Ollama Vision model ready: {self.model}")
        else:
            console.print(
                f"[red]✗ Vision model '{self.model}' not found![/]\n"
                f"  Available: {available}\n"
                f"  Run: ollama pull {self.model}"
            )

    def analyze_image(
        self,
        image_path: str,
        prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """Analyze a single image with a text prompt."""
        if not os.path.exists(image_path):
            return f"Error: Image not found at {image_path}"

        # Encode image to base64
        with open(image_path, "rb") as f:
            image_b64 = base64.b64encode(f.read()).decode("utf-8")

        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt,
                            "images": [image_b64],
                        }
                    ],
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                    },
                },
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "No analysis generated.")

        except requests.exceptions.ConnectionError:
            return "Error: Cannot connect to Ollama server."
        except requests.exceptions.Timeout:
            return "Error: Vision analysis timed out."
        except Exception as e:
            console.print(f"[red]Vision analysis failed: {e}[/]")
            return f"Analysis failed: {str(e)}"

    def analyze_multiple_images(
        self,
        image_paths: List[str],
        prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        """Analyze multiple images one at a time, then synthesize."""
        if not image_paths:
            return "No images to analyze."

        individual_analyses = []

        for i, path in enumerate(image_paths):
            if not os.path.exists(path):
                individual_analyses.append(f"Figure {i+1}: Image not found")
                continue

            figure_prompt = (
                f"This is Figure {i+1} from a scientific paper.\n"
                f"Context: {prompt}\n"
                f"Describe this figure in detail: type, axes, data, key findings."
            )

            analysis = self.analyze_image(
                path, figure_prompt, temperature, max_tokens=512,
            )
            individual_analyses.append(f"**Figure {i+1}:**\n{analysis}")

        combined = "\n\n".join(individual_analyses)

        # Synthesize
        synthesis_prompt = (
            f"Original query: {prompt}\n\n"
            f"Analyses of {len(image_paths)} figures:\n\n"
            f"{combined}\n\n"
            f"Provide:\n"
            f"1. Summary of each figure\n"
            f"2. How they relate to the query\n"
            f"3. Key comparisons and insights"
        )

        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": synthesis_prompt}],
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                    },
                },
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", combined)
        except Exception:
            return combined