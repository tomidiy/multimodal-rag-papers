.PHONY: help setup install models dirs env ingest ingest-with-figures query ui analyze demo test clean clean-all

# Default target
help:
	@echo ""
	@echo "Multi-Modal RAG over Scientific Papers"
	@echo "======================================="
	@echo ""
	@echo "Setup:"
	@echo "  make setup      - Create venv + install deps + pull models"
	@echo "  make install    - Install Python dependencies only"
	@echo "  make models     - Pull Ollama models only"
	@echo ""
	@echo "Run:"
	@echo "  make ingest     - Parse and embed PDFs from data/papers/"
	@echo "  make query      - Interactive query mode"
	@echo "  make ui         - Launch Gradio web UI"
	@echo "  make analyze    - Run deep paper analysis"
	@echo ""
	@echo "Other:"
	@echo "  make demo       - Generate example outputs"
	@echo "  make test       - Run health check"
	@echo "  make clean      - Remove extracted data and vector store"
	@echo "  make clean-all  - Remove everything including venv"
	@echo ""

# ─── Setup ─────────────────────────────────────────────

setup: dirs env install models
	@echo ""
	@echo "Setup complete! Next steps:"
	@echo "  1. Activate venv:  source venv/bin/activate"
	@echo "  2. Start Ollama:   ollama serve"
	@echo "  3. Add PDFs:       cp your_paper.pdf data/papers/"
	@echo "  4. Ingest:         make ingest"
	@echo "  5. Query:          make query"
	@echo "  6. Web UI:         make ui"

install:
	python3 -m venv venv
	venv/bin/pip install --upgrade pip
	venv/bin/pip install -r requirements.txt

models:
	ollama pull llava:7b

dirs:
	mkdir -p data/papers data/extracted/texts data/extracted/images data/extracted/tables data/vector_store

env:
	@if [ ! -f .env ]; then cp .env.example .env && echo "Created .env from .env.example"; fi

# ─── Run ───────────────────────────────────────────────

ingest:
	venv/bin/python ingest.py --pdf-dir data/papers

ingest-with-figures:
	venv/bin/python ingest.py --pdf-dir data/papers --describe-figures

query:
	venv/bin/python query.py --interactive

ui:
	venv/bin/python app.py

analyze:
	venv/bin/python analyze_paper.py

demo:
	venv/bin/python generate_examples.py

# ─── Maintenance ───────────────────────────────────────

test:
	@echo "Checking Ollama..."
	@curl -s http://localhost:11434/api/tags | python3 -c "import sys,json; models=json.load(sys.stdin).get('models',[]); print('  Models:', [m.get('name','?') for m in models])" 2>/dev/null || echo "  Ollama not running! Start with: ollama serve"
	@echo ""
	@echo "Checking Python imports..."
	@venv/bin/python -c "from src.rag_pipeline import RAGPipeline; print('  All imports OK')"
	@echo ""
	@echo "Checking vector store..."
	@venv/bin/python -c "from src.vector_store import VectorStore; vs=VectorStore(); print('  Vector store:', vs.get_stats())"

clean:
	rm -rf data/extracted/texts/* data/extracted/images/* data/extracted/tables/*
	rm -rf data/vector_store/*
	@echo "Cleaned extracted data and vector store"

clean-all: clean
	rm -rf venv/
	rm -f analysis_report_*.json paper_summary_*.md
	@echo "Cleaned everything including venv"