import io
import re
from google import genai
from PIL import Image, ImageEnhance, ImageOps
import pymupdf
import pytesseract
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

st.set_page_config(page_title="Document RAG & Citation Assistant", layout="wide")
st.title("Document RAG & Citation Assistant")
st.caption("PDF / Image Extraction (PyMuPDF, Tesseract OCR + Gemini Vision) + Chunking, Search & Citations")


def get_gemini_api_key() -> str:
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
        return str(key).strip() if key else ""
    except Exception:
        return ""


def clean_text_basic(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(
        r"^(based on the image provided,?\s*)?(here is (a |the )?(transcription|summary)[^:\n]*:\s*)",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    text = re.sub(r"[~|_`^=]{2,}", " ", text)
    text = re.sub(r"(?<!\S)[~|`^©£®](?!\S)", " ", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    lines = [ln for ln in lines if ln]
    merged = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", merged).strip()


def looks_garbled_or_incomplete(text: str) -> bool:
    tokens = re.findall(r"\S+", text or "")
    words = re.findall(r"[A-Za-z0-9]+", text or "")
    if len(words) < 18:
        return True

    common_words = {
        "a", "i", "is", "in", "it", "to", "of", "on", "or", "an", "as", "at",
        "by", "be", "we", "he", "no", "so", "if", "up", "the", "and", "for",
        "are", "but", "not", "you", "all", "can", "had", "her", "was", "one",
        "our", "out", "day", "get", "has", "him", "his", "how", "man", "new",
        "now", "old", "see", "two", "way", "who", "boy", "did", "its", "let",
        "put", "say", "she", "too", "use", "tree", "node", "root", "left",
        "right", "order", "binary", "traversal", "sub", "subtree", "visit",
        "register", "processor", "memory", "instruction", "data", "load", "cpu",
    }

    known_hits = sum(1 for w in words if w.lower() in common_words)
    known_ratio = known_hits / max(1, len(words))

    noisy_tokens = [t for t in tokens if re.search(r"[@#%^&*_=+~`|<>\\©£]", t)]
    symbol_ratio = len(noisy_tokens) / max(1, len(tokens))

    short_choppy = sum(1 for w in words if len(w) <= 2 and w.lower() not in common_words)
    choppy_ratio = short_choppy / max(1, len(words))

    return known_ratio < 0.14 or symbol_ratio > 0.08 or choppy_ratio > 0.25


def preprocess_for_ocr(img: Image.Image) -> Image.Image:
    gray = ImageOps.grayscale(img)
    auto_img = ImageOps.autocontrast(gray, cutoff=1)
    enhanced = ImageEnhance.Contrast(auto_img).enhance(1.35)
    return ImageEnhance.Sharpness(enhanced).enhance(1.2)


def run_ocr(img: Image.Image, dpi_mode: str = "Gentle (Handwriting/Scan)", psm: int = 6) -> str:
    target = preprocess_for_ocr(img) if dpi_mode == "Gentle (Handwriting/Scan)" else img
    raw = pytesseract.image_to_string(target, config=f"--oem 3 --psm {psm}")
    return clean_text_basic(raw)


def _candidate_models(client: genai.Client, preferred: str) -> list[str]:
    models = [preferred]
    for m in [
        "gemini-3.1-flash-lite",
        "gemini-3-flash",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    ]:
        if m not in models:
            models.append(m)
    try:
        listed = []
        for item in client.models.list():
            name = (getattr(item, "name", "") or "").replace("models/", "")
            if name and "gemini" in name.lower() and "embedding" not in name.lower():
                listed.append(name)
        listed.sort(key=lambda x: (0 if "flash" in x.lower() else 1, x))
        for m in listed:
            if m not in models:
                models.append(m)
    except Exception:
        pass
    return models


def extract_with_vision(
    img: Image.Image,
    api_key: str,
    preferred_model: str = "gemini-3.1-flash",
) -> tuple[str, str]:
    client = genai.Client(api_key=api_key)
    prompt = (
        "Transcribe this study page cleanly and accurately. "
        "Start directly with the text content—do NOT write intro phrases like 'Based on the image'. "
        "Use proper English/DSA/COA words and avoid garbled symbols or random letters. "
        "Describe any diagram, register flow, or tree nodes clearly."
    )
    last_err = None
    for model_name in _candidate_models(client, preferred_model):
        try:
            resp = client.models.generate_content(model=model_name, contents=[img, prompt])
            cleaned = clean_text_basic(resp.text or "")
            if cleaned:
                return cleaned, model_name
        except Exception as e:
            last_err = e
            if "404" in str(e) or "NOT_FOUND" in str(e):
                continue
            raise
    if last_err:
        raise last_err
    return "", preferred_model


@st.cache_data(show_spinner="Extracting and checking pages...")
def process_document(
    file_name: str,
    file_bytes: bytes,
    smart_vision_enabled: bool,
    api_key: str,
    preferred_model: str,
    dpi: int,
    psm: int,
    preprocess_mode: str,
) -> list[dict]:
    ext = file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""
    pages: list[dict] = []

    def resolve_page(img: Image.Image | None, text: str, base_method: str, page_num: int) -> dict:
        final_text = text
        method = base_method
        needs_attention = looks_garbled_or_incomplete(final_text)

        if smart_vision_enabled and api_key and needs_attention and img is not None:
            try:
                vision_text, used_model = extract_with_vision(
                    img, api_key=api_key, preferred_model=preferred_model
                )
                if vision_text.strip():
                    final_text = vision_text
                    method = f"Gemini Vision ({used_model})"
                    needs_attention = looks_garbled_or_incomplete(final_text)
            except Exception as e:
                final_text = f"{final_text}\n[Note: Gemini Vision unavailable: {e}]".strip()

        return {
            "page": page_num,
            "text": final_text,
            "method": method,
            "needs_attention": needs_attention,
        }

    if ext in {"png", "jpg", "jpeg", "webp"}:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        ocr_txt = run_ocr(img, dpi_mode=preprocess_mode, psm=psm)
        pages.append(resolve_page(img, ocr_txt, "OCR", 1))
        return pages

    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    for idx in range(len(doc)):
        page = doc[idx]
        embedded_txt = clean_text_basic(page.get_text("text") or "")
        pil_img = None

        if len(embedded_txt.split()) < 18 or looks_garbled_or_incomplete(embedded_txt) or smart_vision_enabled:
            pix = page.get_pixmap(dpi=dpi)
            pil_img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")

        if len(embedded_txt.split()) >= 18 and not looks_garbled_or_incomplete(embedded_txt):
            pages.append(resolve_page(pil_img, embedded_txt, "PDF Text", idx + 1))
        else:
            ocr_txt = run_ocr(pil_img, dpi_mode=preprocess_mode, psm=psm) if pil_img else ""
            chosen = ocr_txt if len(ocr_txt) >= len(embedded_txt) else embedded_txt
            pages.append(resolve_page(pil_img, chosen, "OCR", idx + 1))

    doc.close()
    return pages


def make_chunks(pages: list[dict], chunk_size: int = 700, overlap: int = 120) -> list[dict]:
    chunks = []
    cid = 0
    for p in pages:
        clean = " ".join((p["text"] or "").split())
        if not clean:
            continue
        start = 0
        while start < len(clean):
            end = min(start + chunk_size, len(clean))
            if end < len(clean):
                sp = clean.rfind(" ", start + int(chunk_size * 0.6), end)
                if sp != -1 and sp > start:
                    end = sp
            piece = clean[start:end].strip()
            if piece:
                chunks.append({
                    "chunk_id": cid,
                    "page": p["page"],
                    "text": piece,
                    "method": p["method"],
                    "needs_attention": p["needs_attention"],
                })
                cid += 1
            if end >= len(clean):
                break
            start = max(start + 1, end - overlap)
    return chunks


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9]+", (s or "").lower()))


def search_chunks(query: str, chunks: list[dict], top_k: int = 4) -> list[dict]:
    if not query.strip() or not chunks:
        return []
    vec = TfidfVectorizer(stop_words="english")
    mat = vec.fit_transform([c["text"] for c in chunks])
    q_vec = vec.transform([query])
    sims = cosine_similarity(q_vec, mat).flatten()
    q_terms = _tokens(query)

    scored = []
    for i, c in enumerate(chunks):
        hits = len(q_terms & _tokens(c["text"]))
        scored.append((float(sims[i]) + 0.05 * hits, c))

    scored.sort(key=lambda x: x[0], reverse=True)
    matched = [item[1] for item in scored[:top_k] if item[0] > 0]
    return matched if matched else [scored[0][1]]


def _clean_bullet_snippet(raw_snippet: str) -> str:
    cleaned = re.sub(r"^[\s•●▪◦\-–—*.,;:]+", "", (raw_snippet or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def format_answers(query: str, top_chunks: list[dict]) -> str:
    q_terms = _tokens(query)
    out = []
    for c in top_chunks:
        sents = re.split(r"(?<=[.!?।])\s+", c["text"])
        sents.sort(key=lambda s: len(q_terms & _tokens(s)), reverse=True)
        raw_snippet = " ".join(sents[:2]).strip() or c["text"][:240]
        snippet = _clean_bullet_snippet(raw_snippet)
        warn = " *(Check source page—scan may have handwriting/diagram noise)*" if c["needs_attention"] else ""
        out.append(f"- {snippet} **[Page {c['page']} | Chunk #{c['chunk_id']}]**{warn}")
    return "\n".join(out)


api_key = get_gemini_api_key()

with st.sidebar:
    st.header("Easy Student Mode")
    smart_vision_enabled = st.toggle(
        "Smart Handwriting & Diagram Reader",
        value=bool(api_key),
        help="Automatically uses Gemini Vision when scanned/handwritten pages look noisy or incomplete.",
    )
    if not api_key:
        st.info("Add GEMINI_API_KEY in Streamlit Secrets for cleaner handwriting and diagram extraction.")

    with st.expander("Advanced Settings (Optional)"):
        preferred_model = st.selectbox(
            "Gemini Model",
            ["gemini-3.1-flash", "gemini-3.1-flash-lite", "gemini-2.5-flash"],
            index=0,
        )
        preprocess_mode = st.selectbox(
            "OCR Filter",
            ["Gentle (Handwriting/Scan)", "Hard Threshold (Printed/Clean)"],
            index=0,
        )
        dpi = st.select_slider("PDF Render DPI", options=[150, 200, 250, 300], value=250)
        psm = st.selectbox("Tesseract PSM Mode", options=[6, 4, 3, 11], index=0)
        chunk_size = st.slider("Chunk Size (chars)", 300, 1500, 700, 100)
        overlap = st.slider("Chunk Overlap (chars)", 0, 300, 120, 20)
        top_k = st.slider("Top Chunks to Retrieve", 1, 8, 4)

uploaded = st.file_uploader("Upload a PDF or Image", type=["pdf", "png", "jpg", "jpeg", "webp"])

if uploaded is not None:
    try:
        pages = process_document(
            uploaded.name,
            uploaded.getvalue(),
            smart_vision_enabled,
            api_key,
            preferred_model,
            dpi,
            psm,
            preprocess_mode,
        )
        chunks = make_chunks(pages, chunk_size=chunk_size, overlap=overlap)
        clear_pages = sum(1 for p in pages if not p["needs_attention"])

        st.success(f"{len(pages)} page(s) processed ({clear_pages} clear) • {len(chunks)} searchable chunk(s) ready.")

        question = st.text_input(
            "Ask a question from the uploaded document",
            placeholder="e.g., What is a register or inorder traversal?",
        )
        if question.strip():
            if not chunks:
                st.warning("No searchable text could be extracted from this file.")
            else:
                top_chunks = search_chunks(question, chunks, top_k=top_k)
                st.markdown("### Answer / Key Matches")
                st.markdown(format_answers(question, top_chunks))

                st.markdown("### Cited Sources")
                for c in top_chunks:
                    with st.expander(f"Page {c['page']} — Chunk #{c['chunk_id']} ({c['method']})"):
                        st.write(c["text"])

        full_dump = "\n\n".join(f"--- Page {p['page']} [{p['method']}] ---\n{p['text']}" for p in pages)
        with st.expander("View Full Extracted Text & Download"):
            st.text_area("Extracted Text", value=full_dump, height=260)
            st.download_button(
                "Download Extracted Text",
                data=full_dump,
                file_name=f"{uploaded.name.rsplit('.', 1)[0]}_extracted.txt",
                mime="text/plain",
            )
    except Exception as e:
        st.error(f"Error while processing file: {e}")
else:
    st.info("Upload a PDF or image above to get started.")
