# PDF RAG Learning App

A small, learning-focused app for exploring retrieval-augmented generation (RAG) with PDF documents.

## Current status

The app accepts PDFs, extracts text page by page, and previews overlapping text chunks with their source page metadata. Clicking **Index selected PDFs** sends chunks to OpenAI for embeddings, then stores vectors, text, and source metadata in a persistent local Chroma collection. The search panel retrieves relevant chunks, sends them with the question to OpenAI for an answer, and displays the supporting passages with source details.

## Run locally

In PowerShell, from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
$env:OPENAI_API_KEY = "your-api-key"
streamlit run src/rag_app/app.py
```

Set `OPENAI_API_KEY` in your environment before indexing PDFs or asking questions. Questions and retrieved document passages are sent to OpenAI for embedding and answer generation. Keep API keys private and never commit them. The local Chroma database is stored in `chroma/`, which is excluded from Git along with the virtual environment, local document data, and secrets.

To install the optional local embedding dependency:

```powershell
python -m pip install -e ".[local-embeddings]"
```

## Evaluate retrieval

Index the PDF named in `evaluation/rag_questions.json` through the app first.
With `OPENAI_API_KEY` set, run this from the project directory:

```powershell
python -m rag_app.retrieval_evaluation
```

The runner retrieves the top three chunks for each question, prints their source
pages, and reports Hit@3, Precision@3, and Recall@3 for answerable questions.
Scores use unique relevant source pages: precision divides relevant retrieved
pages by three, and recall divides them by the question's expected evidence
pages. Scores are averaged across answerable questions. Unanswerable questions
are shown but not scored; answer generation and abstention are evaluated
separately.

The local method uses `all-MiniLM-L6-v2`. Its model files download the first time the method runs; after that, embedding runs on your computer without sending the text to an embedding API.

The Ollama method expects Ollama to be running locally at `http://localhost:11434` and the `nomic-embed-text` model to be available (`ollama pull nomic-embed-text`). It can also be given a different model name or base URL when called.
