# Melvin RAG Engine

A Retrieval-Augmented Generation (RAG) application built from scratch to understand and implement the fundamentals of document retrieval and LLM-powered question answering.

The project uses document chunking, Hugging Face embeddings, ChromaDB and a Groq-powered LLM to retrieve relevant information from a custom knowledge base and generate context-aware answers.

## Project Overview

The objective of this project is to build a functional RAG system while understanding each component of the retrieval and generation pipeline.

The application ingests Markdown documents, splits them into meaningful chunks, generates vector embeddings, stores them in ChromaDB, and retrieves relevant content using semantic similarity.

The retrieved context is then passed to an LLM to generate answers grounded in the knowledge base.

## Architecture

```text
Markdown Knowledge Base
          |
          v
   Document Loading
          |
          v
 Markdown-Aware Chunking
          |
          v
  Hugging Face Embeddings
          |
          v
      ChromaDB
          |
          v
   Semantic Retrieval
          |
          v
   Retrieved Context
          |
          v
      Groq LLM
          |
          v
    Generated Answer
          |
          v
    Gradio Interface
```



## Implemented Features

- **Document ingestion:** Loads Markdown documents recursively from the knowledge base.
- **Markdown-aware chunking:** Splits documents while preserving heading and section context.
- **Embedding generation:** Uses Hugging Face Sentence Transformers to generate vector embeddings.
- **Vector database:** Stores document chunks and embeddings using ChromaDB.
- **Semantic search:** Retrieves relevant document chunks based on query similarity.
- **LLM integration:** Uses Groq's API with an OpenAI-compatible client to generate answers.
- **Context-aware generation:** Provides retrieved document context to the LLM and instructs it to answer using the available information.
- **Interactive interface:** Provides a conversational interface using Gradio.

## Technology Stack

| Technology                         | Purpose                             |
| ---------------------------------- | ----------------------------------- |
| Python                             | Core development                    |
| Hugging Face Sentence Transformers | Text embeddings                     |
| ChromaDB                           | Vector database                     |
| LangChain                          | Document loading and text splitting |
| Groq API                           | LLM-powered answer generation       |
| Gradio                             | Chat interface                      |
| NumPy / Scikit-learn               | Vector similarity experiments       |
| tiktoken                           | Token counting                      |

## Project Structure

```text
melvin-rag-engine/
│
├── knowledge-base/
│   ├── employees/
│   ├── products/
│   ├── company/
│   └── contracts/
│
├── src/
│   └── basic_rag.py
│
├── vector_db/
│
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Melvin1391/melvin-rag-engine.git
cd melvin-rag-engine
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

### 5. Run the application

```bash
python src/basic_rag.py
```

The Gradio interface will launch in your browser.

## Current Implementation

The current version implements a basic end-to-end RAG pipeline with:

- Markdown document ingestion and chunking.
- Local embedding generation using Hugging Face.
- Vector storage using ChromaDB.
- Semantic similarity-based retrieval.
- Context-grounded answer generation using Groq.
- Interactive question answering through Gradio.

## Future Improvements

Potential areas for further exploration:

- BM25 keyword-based retrieval.
- Hybrid search and Reciprocal Rank Fusion (RRF).
- Query rewriting and multi-query retrieval.
- Improved retrieval evaluation.
- Answer quality and faithfulness evaluation.
- More advanced document preprocessing.

These improvements will be explored incrementally as the project evolves.

## Development Approach

This project is being developed incrementally, starting with the fundamentals of RAG.

Each component is implemented and tested individually to understand how document processing, embeddings, vector search and LLM-based generation work together.

The focus is on understanding the underlying concepts while building a practical and functional RAG application.

## Project Status

**In Development**
