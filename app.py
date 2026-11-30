import re
import streamlit as st
from pypdf import PdfReader

st.set_page_config(
    page_title="Document RAG & Citation Assistant",
    page_icon="📄",
    layout="centered",
)

st.title("📄 Document RAG & Citation Assistant")
st.caption("Upload a PDF or test with built-in sample notes to get answers with citations.")

SAMPLE_CHUNKS = [
    {
        "page": 1,
        "text": (
            "Retrieval-Augmented Generation (RAG) combines document retrieval with answer "
            "generation so responses stay grounded in source material. Chunking splits long "
            "documents into smaller passages with overlap so relevant context is not lost."
        ),
    },
    {
        "page": 2,
        "text": (
            "A binary tree is a hierarchical data structure where each node has at most two "
            "children, typically referred to as the left child and the right child. The topmost "
            "node is called the root node, and nodes without children are leaf nodes."
        ),
    },
    {
        "page": 3,
        "text": (
            "Source citations help verify where an answer came from. Showing page numbers "
            "alongside retrieved passages makes it easier to check accuracy and avoid "
            "unsupported claims."
        ),
    },
]


def chunk_text(text: str, page_num: int, chunk_size: int = 350, overlap: int = 60):
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        part = cleaned[start : start + chunk_size].strip()
        if part:
            chunks.append({"page": page_num, "text": part})
        start += step
    return chunks


@st.cache_data(show_spinner="Reading and chunking PDF...")
def extract_pdf_chunks(file_bytes: bytes) -> list[dict]:
    from io import BytesIO

    reader = PdfReader(BytesIO(file_bytes))
    all_chunks = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = page.extract_text() or ""
        all_chunks.extend(chunk_text(txt, page_num=idx))
    return all_chunks


def retrieve_top_chunks(query: str, chunks: list[dict], top_k: int = 3) -> list[dict]:
    words = [w.lower() for w in re.findall(r"[a-zA-Z0-9]+", query) if len(w) > 2]
    if not words:
        return chunks[:top_k]

    scored = []
    for item in chunks:
        low = item["text"].lower()
        score = sum(low.count(w) for w in words)
        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    if scored:
        return [item for _, item in scored[:top_k]]
    return chunks[:top_k]


uploaded_file = st.file_uploader("Upload a PDF file (optional)", type=["pdf"])

if uploaded_file is not None:
    chunks = extract_pdf_chunks(uploaded_file.getvalue())
    if not chunks:
        st.warning("PDF se text extract nahi ho paya; sample notes use kiye ja rahe hain.")
        chunks = SAMPLE_CHUNKS
    else:
        st.success(f"Loaded {len(chunks)} chunks from **{uploaded_file.name}**.")
else:
    chunks = SAMPLE_CHUNKS
    st.info("Using built-in sample chunks (Pages 1–3). Upload a PDF above to use your own document.")

question = st.text_input(
    "Ask a question from the document",
    placeholder="e.g., What is a binary tree or how does RAG work?",
)

if question.strip():
    top_matches = retrieve_top_chunks(question, chunks, top_k=3)
    st.subheader("Answer & Citations")
    for match in top_matches:
        st.markdown(f"**[Page {match['page']}]** {match['text']}")
