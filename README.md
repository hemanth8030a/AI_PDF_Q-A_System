# 📚 AI PDF Question Answering System (RAG)

A Retrieval-Augmented Generation (RAG) web application built with **Python**, **Streamlit**, **ChromaDB**, **Sentence-Transformers**, and the **Groq API**. Upload single or multiple PDF documents, ask natural-language questions, and receive grounded answers with page-level source citations.

## ✨ Features
- **Multi-PDF Ingestion & Overlapping Chunking:** Extracts text page-by-page with `pypdf` and splits content into overlapping chunks (`800` characters with `150`-character overlap) to preserve cross-boundary context.
- **Local Vector Indexing:** Generates dense embeddings locally using `all-MiniLM-L6-v2` (`sentence-transformers`) and indexes them in **ChromaDB** without requiring a paid embedding API.
- **Page-Level Source Citations:** Tracks file names and page numbers in vector metadata, displaying inline citations (`[filename.pdf - Page 2]`) alongside expandable raw context snippets.
- **Hallucination Guardrails:** Uses low-temperature generation (`0.1`) and strict context-grounding prompts so the model declines to answer when facts are absent from the uploaded documents.
- **Configurable Retrieval & Streaming:** Adjust Top-K retrieved chunks in real time and stream responses token-by-token.

## 🛠️ Tech Stack
- **Language:** Python 3.10+
- **Frontend UI:** Streamlit
- **Vector Database:** ChromaDB
- **Embeddings:** HuggingFace `sentence-transformers` (`all-MiniLM-L6-v2`)
- **LLM Inference:** Groq Python SDK
- **PDF Parsing:** `pypdf`

## 🚀 Getting Started

### 1. Clone the Repository

git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
cd your-repo-name
2. Install Dependencies
Bash
pip install -r requirements.txt
3. Configure Environment Variables
Create a .env file in the root directory and add your Groq API key (get a free key at console.groq.com):

Code snippet
GROQ_API_KEY=gsk_your_api_key_here
4. Run the Application
Bash
streamlit run app.py
(Note: On first launch, all-MiniLM-L6-v2 (~90 MB) downloads automatically and caches locally.)

📂 Project Structure
Plaintext
├── app.py              # Main Streamlit UI, PDF chunking, ChromaDB indexing, and RAG loop
├── requirements.txt    # Python package dependencies
└── .env                # Environment variables (excluded from Git)
