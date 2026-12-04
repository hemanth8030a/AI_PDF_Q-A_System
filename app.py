import os
import hashlib
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions

load_dotenv()

st.set_page_config(page_title="AI PDF Q&A (RAG)", page_icon="📚", layout="wide")
st.title("📚 AI PDF Question Answering System")

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    st.error("GROQ_API_KEY not found. Add it to your .env file.")
    st.stop()

client = Groq(api_key=api_key)

# 1. Cache the local embedding model and in-memory ChromaDB client
@st.cache_resource
def get_chroma_client():
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    chroma = chromadb.Client()
    return chroma, embed_fn

chroma_client, embedding_fn = get_chroma_client()

# 2. Fetch active models dynamically from Groq
try:
    available_models = [
        m.id for m in client.models.list().data
        if "whisper" not in m.id and "guard" not in m.id
    ]
    available_models.sort()
except Exception as e:
    st.error(f"Could not fetch models: {e}")
    st.stop()

# 3. Helper functions for chunking and indexing PDFs
def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]

def index_uploaded_pdfs(uploaded_files) -> str:
    # Build a unique collection name based on uploaded file names & sizes
    file_sig = "".join(f"{f.name}_{f.size}" for f in uploaded_files)
    collection_name = "pdf_" + hashlib.md5(file_sig.encode()).hexdigest()[:12]

    # Return existing collection if already indexed in this session
    existing_names = [c.name for c in chroma_client.list_collections()]
    if collection_name in existing_names:
        return collection_name

    collection = chroma_client.create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
    )

    docs, metadatas, ids = [], [], []
    chunk_counter = 0

    for pdf_file in uploaded_files:
        reader = PdfReader(pdf_file)
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for chunk in chunk_text(page_text):
                docs.append(chunk)
                metadatas.append({"source": pdf_file.name, "page": page_num})
                ids.append(f"chunk_{chunk_counter}")
                chunk_counter += 1

    if docs:
        collection.add(documents=docs, metadatas=metadatas, ids=ids)

    return collection_name

# 4. Sidebar: Upload PDFs & Configure Retrieval
with st.sidebar:
    st.header("1. Upload Documents")
    uploaded_pdfs = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    st.header("2. Settings")
    model_choice = st.selectbox("Model", options=available_models, index=0)
    top_k = st.slider("Chunks to retrieve (Top-K)", min_value=2, max_value=8, value=4)

    if st.button("Clear Chat"):
        st.session_state.pdf_chat = []
        st.rerun()

if "pdf_chat" not in st.session_state:
    st.session_state.pdf_chat = []

# 5. Stop until PDFs are uploaded and indexed
if not uploaded_pdfs:
    st.info("👈 Upload one or more PDF documents in the sidebar to begin asking questions.")
    st.stop()

with st.spinner("Indexing PDF documents into vector store..."):
    active_collection_name = index_uploaded_pdfs(uploaded_pdfs)
    collection = chroma_client.get_collection(
        name=active_collection_name,
        embedding_function=embedding_fn,
    )

if collection.count() == 0:
    st.error("No extractable text found in the uploaded PDFs (they may be scanned images).")
    st.stop()

st.caption(f"Indexed **{collection.count()}** text chunks across **{len(uploaded_pdfs)}** PDF(s).")

# 6. Render existing Q&A history
for entry in st.session_state.pdf_chat:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry.get("sources"):
            with st.expander("View Retrieved Sources"):
                for src in entry["sources"]:
                    st.markdown(f"**{src['source']} (Page {src['page']})**")
                    st.caption(src["text"])

# 7. Handle new user question
if question := st.chat_input("Ask a question about your PDFs..."):
    st.session_state.pdf_chat.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Retrieve top-K relevant chunks from ChromaDB
    results = collection.query(query_texts=[question], n_results=top_k)
    retrieved_docs = results["documents"][0]
    retrieved_meta = results["metadatas"][0]

    context_blocks = []
    sources_list = []
    for doc, meta in zip(retrieved_docs, retrieved_meta):
        label = f"[{meta['source']} - Page {meta['page']}]"
        context_blocks.append(f"{label}\n{doc}")
        sources_list.append({
            "source": meta["source"],
            "page": meta["page"],
            "text": doc,
        })

    formatted_context = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a precise document Q&A assistant. Answer the user's question using ONLY "
        "the provided PDF context below. Cite the source file and page number in brackets "
        "like [filename.pdf - Page 2]. If the answer is not present in the context, state "
        "clearly that the uploaded documents do not contain that information."
    )

    user_prompt = f"### CONTEXT:\n{formatted_context}\n\n### QUESTION:\n{question}"

    with st.chat_message("assistant"):
        try:
            stream = client.chat.completions.create(
                model=model_choice,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                stream=True,
            )

            def stream_chunks():
                for chunk in stream:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield delta

            answer = st.write_stream(stream_chunks())

            with st.expander("View Retrieved Sources"):
                for src in sources_list:
                    st.markdown(f"**{src['source']} (Page {src['page']})**")
                    st.caption(src["text"])

            st.session_state.pdf_chat.append({
                "role": "assistant",
                "content": answer,
                "sources": sources_list,
            })
        except Exception as e:
            st.error(f"Generation failed: {e}")