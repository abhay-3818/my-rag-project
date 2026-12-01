import io
import re
from google import genai
from PIL import Image, ImageEnhance, ImageOps
import pypdf
import pymupdf
import pytesseract
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

st.set_page_config(page_title="Document RAG & Citation Assistant", layout="wide")
st.title("Document RAG & Citation Assistant")
st.caption("PDF / Image Extraction (PyMuPDF, pypdf, Tesseract OCR + Gemini Vision) + Chunking, Search & Citations")


def get_gemini_api_key() -> str:
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
        return str(key).strip() if key else ""
    except Exception:
        return ""


def clean_ocr_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[~|_`^=]{2,}", " ", text)
    text = re.sub(r"(?<!\S)[~|`^](?!\S)", " ", text)

    cleaned_lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            cleaned_lines.append(line)

    merged = "\n".join(cleaned_lines)
    merged = re.sub(r"\n{3,}", "\n\n", merged)
    return merged.strip()


def diagnose_page_quality(text: str, used_ocr: bool) -> dict:
    words = re.findall(r"[A-Za-z0-9]+", text or "")
    word_count = len(words)

    if word_count == 0:
        return {
            "status": "failed",
            "is_low_text": True,
            "reason": "Bilkul text extract nahi hua (page blank, bahut zyada blur/dark, ya OCR unreadable ho sakta hai).",
            "fix": "GEMINI_API_KEY check karein ya clear scan/photo upload karein.",
        }

    alpha_words = [w for w in words if re.search(r"[A-Za-z]{2,}", w)]
    short_noise_words = [w for w in words if len(w) == 1 and w.lower() not in {"a", "i"}]
    noise_ratio = len(short_noise_words) / max(1, word_count)

    if word_count < 15:
        return {
            "status": "low_text",
            "is_low_text": True,
            "reason": f"Sirf {word_count} words mile—lagta hai page par diagram/drawing zyada hai ya scan/handwriting kam saaf hai.",
            "fix": "Diagram wale pages ke liye original diagram/vision extraction dekhein.",
        }

    if used_ocr and (noise_ratio > 0.25 or len(alpha_words) < max(5, word_count // 4)):
        return {
            "status": "noisy_ocr",
            "is_low_text": False,
            "reason": "OCR text mein kaafi noise/broken words aaye hain (handwriting, shadow, ya low contrast ki wajah se).",
            "fix": "Gemini Vision fallback enable rakhein ya DPI 300 / Gentle mode try karein.",
        }

    return {
        "status": "ok",
        "is_low_text": False,
        "reason": "Text clear aur searchable form mein extract ho gaya hai.",
        "fix": "",
    }


def preprocess_for_ocr(
    img: Image.Image,
    preprocess_style: str = "Gentle (Handwriting/Scan)",
    threshold_value: int = 160,
) -> Image.Image:
    gray = ImageOps.grayscale(img)

    if preprocess_style == "Gentle (Handwriting/Scan)":
        auto_img = ImageOps.autocontrast(gray, cutoff=1)
        enhanced = ImageEnhance.Contrast(auto_img).enhance(1.35)
        sharpened = ImageEnhance.Sharpness(enhanced).enhance(1.2)
        return sharpened

    enhanced = ImageEnhance.Contrast(gray).enhance(1.8)
    bw = enhanced.point(lambda x: 255 if x > threshold_value else 0, mode="1")
    return bw.convert("L")


def run_ocr(
    img: Image.Image,
    enable_preprocess: bool,
    preprocess_style: str,
    psm: int,
    threshold_value: int,
) -> str:
    target_img = (
        preprocess_for_ocr(img, preprocess_style=preprocess_style, threshold_value=threshold_value)
        if enable_preprocess
        else img
    )
    config = f"--oem 3 --psm {psm}"
    raw_text = pytesseract.image_to_string(target_img, config=config)
    return clean_ocr_text(raw_text)


def _find_working_gemini_model(client: genai.Client, preferred_model: str) -> list[str]:
    candidates = [preferred_model]
    for fallback in [
        "gemini-3.1-flash-lite",
        "gemini-3-flash",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    ]:
        if fallback not in candidates:
            candidates.append(fallback)

    try:
        listed_names = []
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            clean_name = name.replace("models/", "")
            supported = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            if not supported or "generateContent" in supported or "generate_content" in supported:
                if clean_name and "gemini" in clean_name.lower() and "embedding" not in clean_name.lower():
                    listed_names.append(clean_name)

        # Prioritize flash/pro models from listed models
        prioritized = sorted(
            listed_names,
            key=lambda n: (
                0 if "flash" in n.lower() else (1 if "pro" in n.lower() else 2),
                n,
            ),
        )
        for name in prioritized:
            if name not in candidates:
                candidates.append(name)
    except Exception:
        pass

    return candidates


def extract_with_gemini_vision(
    img: Image.Image,
    api_key: str,
    model_name: str = "gemini-3.1-flash",
) -> tuple[str, str]:
    client = genai.Client(api_key=api_key)
    prompt = (
        "You are reading a student study page (which may include handwritten notes, code, or diagrams). "
        "Extract all readable text accurately in clean plain text. "
        "If there is a diagram or tree/flowchart, briefly describe its structure and labeled nodes clearly. "
        "Do not invent information that is not visible on the page."
    )

    last_error = None
    for candidate_model in _find_working_gemini_model(client, model_name):
        try:
            response = client.models.generate_content(
                model=candidate_model,
                contents=[img, prompt],
            )
            cleaned = clean_ocr_text(response.text or "")
            if cleaned:
                return cleaned, candidate_model
        except Exception as e:
            last_error = e
            err_str = str(e)
            if "404" in err_str or "NOT_FOUND" in err_str:
                continue
            raise

    if last_error:
        raise last_error
    return "", model_name


@st.cache_data(show_spinner="Extracting and checking pages...")
def extract_pages_structured(
    file_name: str,
    file_bytes: bytes,
    mode: str,
    enable_ocr: bool,
    enable_preprocess: bool,
    preprocess_style: str,
    dpi: int,
    psm: int,
    threshold_value: int,
    use_gemini_vision: bool,
    gemini_api_key: str,
    gemini_model: str,
) -> list[dict]:
    ext = file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""
    pages_data: list[dict] = []

    def maybe_vision_enhance(img: Image.Image, current_text: str, used_ocr: bool):
        diag = diagnose_page_quality(current_text, used_ocr=used_ocr)
        method = "OCR" if used_ocr else "Embedded Text"

        if use_gemini_vision and gemini_api_key and diag["status"] != "ok":
            try:
                vision_text, actual_model = extract_with_gemini_vision(
                    img, api_key=gemini_api_key, model_name=gemini_model
                )
                if len(vision_text.strip()) > len(current_text.strip()):
                    current_text = vision_text
                    method = f"Gemini Vision ({actual_model})"
                    diag = diagnose_page_quality(current_text, used_ocr=False)
                    if diag["status"] != "ok" and len(current_text.split()) >= 10:
                        diag = {
                            "status": "ok",
                            "is_low_text": False,
                            "reason": "Gemini Vision se handwritten/diagram page ka text extract ho gaya hai.",
                            "fix": "",
                        }
            except Exception as e:
                diag["reason"] = f"{diag['reason']} (Vision fallback error: {e})"

        return current_text, method, diag

    if mode == "Image OCR (Tesseract)" or ext in {"png", "jpg", "jpeg", "webp"}:
        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        text = run_ocr(image, enable_preprocess, preprocess_style, psm, threshold_value)
        text, method, diag = maybe_vision_enhance(image, text, used_ocr=True)
        pages_data.append({
            "page": 1,
            "text": text,
            "method": method,
            **diag,
        })
        return pages_data

    if mode == "pypdf (Text only)":
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        for idx, page in enumerate(reader.pages):
            text = clean_ocr_text(page.extract_text() or "")
            diag = diagnose_page_quality(text, used_ocr=False)
            pages_data.append({
                "page": idx + 1,
                "text": text,
                "method": "pypdf Text",
                **diag,
            })
        return pages_data

    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = clean_ocr_text(page.get_text("text") or "")
        used_ocr = False
        pil_img = None

        if len(text.split()) < 15 and enable_ocr:
            pix = page.get_pixmap(dpi=dpi)
            pil_img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            ocr_text = run_ocr(pil_img, enable_preprocess, preprocess_style, psm, threshold_value)
            used_ocr = True
            if len(ocr_text) >= len(text):
                text = ocr_text

        diag = diagnose_page_quality(text, used_ocr=used_ocr)
        method = "OCR" if used_ocr else "Embedded Text"

        if diag["status"] != "ok" and use_gemini_vision and gemini_api_key:
            if pil_img is None:
                pix = page.get_pixmap(dpi=max(150, min(dpi, 200)))
                pil_img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            text, method, diag = maybe_vision_enhance(pil_img, text, used_ocr=used_ocr)

        pages_data.append({
            "page": page_num + 1,
            "text": text,
            "method": method,
            **diag,
        })

    doc.close()
    return pages_data


def pages_to_full_text(pages_data: list[dict]) -> str:
    parts = []
    for item in pages_data:
        txt = (item["text"] or "").strip()
        method = item.get("method", "Text")
        status_note = ""
        if item.get("status") != "ok":
            status_note = f" | Issue: {item.get('reason', 'Low quality')}"
        parts.append(f"--- Page {item['page']} [{method}{status_note}] ---\n{txt if txt else '[No text found]'}")
    return "\n\n".join(parts)


def create_chunks(pages_data: list[dict], chunk_size: int = 700, overlap: int = 120) -> list[dict]:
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

            if end < total_len:
                space_idx = clean_text.rfind(" ", start + int(chunk_size * 0.6), end)
                if space_idx != -1 and space_idx > start:
                    end = space_idx

            piece = clean_text[start:end].strip()
            if piece:
                chunks.append({
                    "chunk_id": chunk_id,
                    "page": page_num,
                    "text": piece,
                    "method": item.get("method", "Text"),
                    "status": item.get("status", "ok"),
                    "reason": item.get("reason", ""),
                })
                chunk_id += 1

            if end >= total_len:
                break

            next_start = max(start + 1, end - overlap)
            if next_start <= start:
                next_start = end
            start = next_start

    return chunks


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9]+", (text or "").lower()))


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
        combined_score = float(scores[idx]) + (0.05 * keyword_hits)
        scored_items.append((combined_score, chunk))

    scored_items.sort(key=lambda x: x[0], reverse=True)
    results = [item[1] for item in scored_items[:top_k] if item[0] > 0]
    return results if results else [scored_items[0][1]]


def build_extractive_answer(query: str, top_chunks: list[dict]) -> str:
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
        warning_note = ""
        if c.get("status") in {"low_text", "noisy_ocr", "failed"}:
            warning_note = f" *(Scan Note: {c.get('reason', 'Check source page')})*"
        lines.append(f"- {best_snippet} **[Page {c['page']} | Chunk #{c['chunk_id']}]**{warning_note}")

    return "\n".join(lines)


gemini_api_key = get_gemini_api_key()

with st.sidebar:
    st.header("Extraction Settings")
    mode = st.radio(
        "Extraction Engine",
        ["PyMuPDF (Recommended)", "pypdf (Text only)", "Image OCR (Tesseract)"],
    )
    use_ocr_fallback = st.checkbox("OCR scanned / low-text PDF pages", value=True)
    enable_preprocess = st.checkbox("Image preprocessing for OCR", value=True)
    preprocess_style = st.selectbox(
        "OCR Preprocessing Style",
        options=["Gentle (Handwriting/Scan)", "Hard Threshold (Printed/Clean)"],
        index=0,
    )
    dpi = st.select_slider("PDF Render DPI (for OCR)", options=[150, 200, 300], value=300)
    psm = st.selectbox(
        "Tesseract PSM Mode",
        options=[6, 4, 3, 11],
        index=0,
        help="6 = Uniform block of text, 4 = Single column variable sizes, 3 = Fully auto, 11 = Sparse text",
    )
    threshold_value = st.slider(
        "Threshold (for Hard Threshold mode)",
        min_value=80,
        max_value=220,
        value=160,
        step=5,
    )

    st.header("Handwriting / Diagram Vision Fallback")
    use_gemini_vision = st.checkbox(
        "Use Gemini Vision for messy/diagram pages",
        value=bool(gemini_api_key),
        help="Requires GEMINI_API_KEY in Streamlit Secrets.",
    )
    gemini_model = st.selectbox(
        "Gemini Vision Model",
        options=["gemini-3.1-flash", "gemini-3.1-flash-lite", "gemini-2.5-flash"],
        index=0,
    )
    if not gemini_api_key:
        st.caption("GEMINI_API_KEY abhi Secrets mein nahi mili—OCR chalega, aur key daalne par handwriting/diagrams bhi better scan honge.")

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
            preprocess_style,
            dpi,
            psm,
            threshold_value,
            use_gemini_vision,
            gemini_api_key,
            gemini_model,
        )
        full_text = pages_to_full_text(pages_data)
        chunks = create_chunks(pages_data, chunk_size=chunk_size, overlap=overlap)

        problem_pages = [p for p in pages_data if p.get("status") != "ok"]
        ok_count = len(pages_data) - len(problem_pages)

        st.success(
            f"Processed {len(pages_data)} page(s) ({ok_count} clear, {len(problem_pages)} need attention) -> {len(chunks)} searchable chunk(s)."
        )

        if problem_pages:
            with st.expander("PDF Scan & Extraction Report (Kya dikkat aayi aur kaise sudharein?)", expanded=True):
                for p in problem_pages:
                    st.warning(
                        f"**Page {p['page']} [{p.get('method', 'Text')}]:** {p['reason']}\n\n"
                        f"**Sudhar / Fix:** {p['fix']}"
                    )

        st.subheader("Ask Questions With Citations")
        question = st.text_input(
            "Ask a question from the uploaded document",
            placeholder="e.g., What is preorder or inorder traversal?",
        )

        if question.strip():
            if not chunks:
                st.warning(
                    "Is PDF/image se koi searchable text nahi nikal paya. "
                    "Kripya check karein ki file blank/blur/locked toh nahi hai ya GEMINI_API_KEY / OCR settings check karein."
                )
            else:
                top_chunks = retrieve_top_chunks(question, chunks, top_k=top_k)

                st.markdown("### Answer / Key Matches")
                st.markdown(build_extractive_answer(question, top_chunks))

                st.markdown("### Cited Sources")
                for c in top_chunks:
                    with st.expander(f"Page {c['page']} — Chunk #{c['chunk_id']} ({c.get('method', 'Text')})"):
                        if c.get("status") != "ok":
                            st.caption(f"Note: {c.get('reason')}")
                        st.write(c["text"])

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
