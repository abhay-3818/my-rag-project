import io
import re
from PIL import Image, ImageEnhance, ImageOps
import pypdf
import pymupdf
import pytesseract
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

st.set_page_config(page_title="Document RAG & Citation Assistant", layout="wide")
st.title("Document RAG & Citation Assistant")
st.caption("PDF / Image Extraction (PyMuPDF, pypdf, Tesseract OCR) + Chunking, Search & Citations")


def preprocess_for_ocr(img: Image.Image, threshold_value: int = 160) -> Image.Image:
    gray = ImageOps.grayscale(img)
    enhanced = ImageEnhance.Contrast(gray).enhance(1.8)
    bw = enhanced.point(lambda x: 255 if x > threshold_value else 0, mode="1")
    return bw.convert("L")


def run_ocr(
    img: Image.Image,
    enable_preprocess: bool,
    psm: int,
    threshold_value: int,
) -> str:
    target_img = preprocess_for_ocr(img, threshold_value) if enable_preprocess else img
    config = f"--oem 3 --psm {psm}"
    return pytesseract.image_to_string(target_img, config=config).strip()


@st.cache_data(show_spinner="Extracting pages...")
def extract_pages_structured(
    file_name: str,
    file_bytes: bytes,
    mode: str,
    enable_ocr: bool,
    enable_preprocess: bool,
    dpi: int,
    psm: int,
    threshold_value: int,
) -> list[dict]:
    """
    Returns list of dicts: [{"page": int, "text": str}]
    """
    ext = file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""
    pages_data: list[dict] = []

    if mode == "Image OCR (Tesseract)" or ext in {"png", "jpg", "jpeg", "webp"}:
        image = Image.open(io.BytesIO(file_bytes))
        text = run_ocr(image, enable_preprocess, psm, threshold_value)
        pages_data.append({"page": 1, "text": text})
        return pages_data

    if mode == "pypdf (Text only)":
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        for idx, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            pages_data.append({"page": idx + 1, "text": text})
        return pages_data

    # Default: PyMuPDF with optional OCR fallback
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = (page.get_text("text") or "").strip()

        if not text and enable_ocr:
            pix = page.get_pixmap(dpi=dpi)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text = run_ocr(img, enable_preprocess, psm, threshold_value)

        pages_data.append({"page": page_num + 1, "text": text})

    doc.close()
    return pages_data


def pages_to_full_text(pages_data: list[dict]) -> str:
    parts = []
    for item in pages_data:
        txt = item["text"].strip()
        parts.append(f"--- Page {item['page']} ---\n{txt if txt else '[No text found]'}")
    return "\n\n".join(parts)


def create_chunks(pages_data: list[dict], chunk_size: int = 700, overlap: int = 120) -> list[dict]:
    """
    Creates overlapping chunks with page and chunk_id metadata.
    """
    chunks: list[dict] = []
    chunk_id = 0

    for item in pages_data:
        page_num = item["page"]
        clean_text = " ".join((item["text"] or "").split())
        if not clean_text:
            continue

        start = 0
        total_len = len(clean_text)

        while start < total_len:
            end = min(start + chunk_size, total_len)
            piece = clean_text[start:end].strip()
            if piece:
                chunks.append({
                    "chunk_id": chunk_id,
                    "page": page_num,
                    "text": piece,
                })
                chunk_id += 1

            if end == total_len:
                break
            start += max(1, chunk_size - overlap)

    return chunks


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9]+", text.lower()))


def retrieve_top_chunks(query: str, chunks: list[dict], top_k: int = 4) -> list[dict]:
    if not query.strip() or not chunks:
        return []

    corpus = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus)
    query_vec = vectorizer.transform([query])

    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    query_terms = _tokenize(query)

    scored_items = []
    for idx, chunk in enumerate(chunks):
        chunk_terms = _tokenize(chunk["text"])
        keyword_hits = len(query_terms & chunk_terms)
        combined_score = float(scores[idx]) + (0.03 * keyword_hits)
        scored_items.append((combined_score, chunk))

    scored_items.sort(key=lambda x: x[0], reverse=True)
    results = [item[1] for item in scored_items[:top_k] if item[0] > 0]
    return results if results else [scored_items[0][1]]


def build_extractive_answer(query: str, top_chunks: list[dict]) -> str:
    """
    Builds a citation-backed summary from retrieved chunks without needing an external API key.
    """
    query_terms = _tokenize(query)
    lines = []

    for c in top_chunks:
        sentences = re.split(r"(?<=[.!?।])\s+", c["text"])
        ranked_sents = sorted(
            sentences,
            key=lambda s: len(query_terms & _tokenize(s)),
            reverse=True,
        )
        best_snippet = " ".join(ranked_sents[:2]).strip() or c["text"][:240]
        lines.append(f"- {best_snippet} **[Page {c['page']} | Chunk #{c['chunk_id']}]**")

    return "\n".join(lines)


with st.sidebar:
    st.header("Extraction Settings")
    mode = st.radio(
        "Extraction Engine",
        ["PyMuPDF (Recommended)", "pypdf (Text only)", "Image OCR (Tesseract)"],
    )
    use_ocr_fallback = st.checkbox("OCR scanned PDF pages", value=True)
    enable_preprocess = st.checkbox("Image preprocessing (contrast + threshold)", value=True)
    dpi = st.select_slider("PDF Render DPI (for OCR)", options=[150, 200, 300], value=300)
    psm = st.selectbox(
        "Tesseract PSM Mode",
        options=[6, 4, 3, 11],
        index=0,
        help="6 = Uniform block of text, 4 = Single column variable sizes, 3 = Fully auto, 11 = Sparse text",
    )
    threshold_value = st.slider(
        "Threshold (clean background)",
        min_value=80,
        max_value=220,
        value=160,
        step=5,
    )

    st.header("RAG & Chunking Settings")
    chunk_size = st.slider("Chunk Size (chars)", min_value=300, max_value=1500, value=700, step=100)
    overlap = st.slider("Chunk Overlap (chars)", min_value=0, max_value=300, value=120, step=20)
    top_k = st.slider("Top Chunks to Retrieve", min_value=1, max_value=8, value=4)

uploaded_file = st.file_uploader(
    "Upload a PDF or Image",
    type=["pdf", "png", "jpg", "jpeg", "webp"],
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()

    try:
        pages_data = extract_pages_structured(
            uploaded_file.name,
            file_bytes,
            mode,
            use_ocr_fallback,
            enable_preprocess,
            dpi,
            psm,
            threshold_value,
        )
        full_text = pages_to_full_text(pages_data)
        chunks = create_chunks(pages_data, chunk_size=chunk_size, overlap=overlap)

        st.success(f"Extracted {len(pages_data)} page(s) into {len(chunks)} searchable chunk(s).")

        # RAG Question & Citation Section
        st.subheader("Ask Questions With Citations")
        question = st.text_input(
            "Ask a question from the uploaded document",
            placeholder="e.g., What is the main topic or definition explained here?",
        )

        if question.strip():
            if not chunks:
                st.warning("Document mein koi searchable text nahi mila.")
            else:
                top_chunks = retrieve_top_chunks(question, chunks, top_k=top_k)

                st.markdown("### Answer / Key Matches")
                st.markdown(build_extractive_answer(question, top_chunks))

                st.markdown("### Cited Sources")
                for c in top_chunks:
                    with st.expander(f"Page {c['page']} — Chunk #{c['chunk_id']}"):
                        st.write(c["text"])

        # Raw Extracted Text Section
        with st.expander("View Full Extracted Text & Download"):
            st.text_area("Result", value=full_text, height=300)
            st.download_button(
                label="Download Extracted Text",
                data=full_text,
                file_name=f"{uploaded_file.name.rsplit('.', 1)[0]}_extracted.txt",
                mime="text/plain",
            )

    except pytesseract.TesseractNotFoundError:
        st.error("Tesseract binary nahi mila. packages.txt mein tesseract-ocr check karo.")
    except Exception as e:
        st.error(f"Error while processing file: {e}")
else:
    st.info("Upar se ek PDF ya image upload karo.")
