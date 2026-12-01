# Multi-Tool Agent

A LangGraph agent that answers questions using three tools: PDF retrieval (RAG), web search, and a calculator.

## Stack

- Groq `openai/gpt-oss-20b` — LLM
- Gemini `gemini-embedding-001` — embeddings
- FAISS — vector store
- LangGraph — agent loop
- Tavily — web search

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Create a `.env` file in the project root:

```
GROQ_API_KEY=your_key_here
GOOGLE_API_KEY=your_key_here
TAVILY_API_KEY=your_key_here
```

3. Place the PDF at `alice.pdf` in the project root, then run `Agent.ipynb` from top to bottom.

## Usage

The agent tries `pdf_memory` first, falls back to `web_search` when the PDF has no relevant passage, and uses `calculator` for arithmetic. Answers cite `[PDF page N]`, a source URL, or `[calculator]`.

The FAISS index is saved as `alice_faiss_index/` and reused on later runs. Delete the folder after changing the PDF.

## Project Structure

```
.
├── Agent.ipynb
├── alice.pdf            # Not committed
├── requirements.txt
├── .env                 # Not committed
└── README.md
```
