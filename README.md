# RagCopilot

A Retrieval-Augmented Generation (RAG) Copilot application that leverages vector databases and large language models to provide intelligent question-answering capabilities.

## Features

- Multiple application modes (standard, auto, hybrid, multi-query)
- ChromaDB vector database integration
- Semantic search and retrieval
- Question-answering with context

## Files

- `app.py` - Main application
- `app_auto.py` - Auto-retrieval mode
- `app_auto_multi.py` - Multi-query auto-retrieval mode
- `app_hybrid.py` - Hybrid retrieval mode
- `app_sandbox.py` - Sandbox environment for testing
- `rag_qa.py` - RAG question-answering implementation
- `retrieval_test.py` - Retrieval system tests
- `csv_to_notes.py` - Convert CSV data to notes format
- `sandbox_run.py` - Sandbox runner

## Setup

1. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

2. Install dependencies (add your requirements.txt)

3. Run the application:
```bash
python app.py
```

## Data

The `data/` directory contains the source documents used for retrieval.
The `chroma_db/` directory stores the vector database.

## License

MIT
