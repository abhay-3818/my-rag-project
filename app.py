import io
from PIL import Image, ImageEnhance, ImageOps
import pypdf
import pymupdf
import pytesseract
import streamlit as st

st.set_page_config(page_title="PDF & OCR Extractor", layout="wide")
st.title("PDF & Image Text / OCR Extractor")
st.caption("Uses PyMuPDF, pypdf, Pillow preprocessing, and Tesseract OCR")


def preprocess_for_ocr(img: Image.Image, threshold_value: int = 160) -> Image.Image:
    gray = ImageOps.grayscale(img)
    enhanced = ImageEnhance.Contrast(gray).enhance(1.8)
    # Binarize to reduce faint noise/background shading
    bw = enhanced.point(lambda x: 255 if x > threshold_value else 0, mode="1")
    return bw.convert("L")


def run_ocr(img: Image.Image, enable_preprocess: bool, psm: int, threshold_value: int) -> str:
    target_img = preprocess_for_ocr(img, threshold_value) if enable_preprocess else img
    config = f"--oem 3 --psm {psm}"
    return pytesseract.image_to_string(target_img, config=config).strip()


@st.cache_data(show_spinner="Extracting text with PyMuPDF...")
def extract_with_pymupdf(
    file_bytes: bytes,
    enable_ocr: bool,
    enable_preprocess: bool,
    dpi: int,
    psm: int,
    threshold_value: int,
) -> str:
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    chunks = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text").strip()

        if not text and enable_ocr:
            pix = page.get_pixmap(dpi=dpi)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text = run_ocr(img, enable_preprocess, psm, threshold_value)

        chunks.append(f"--- Page {page_num + 1} ---\n{text if text else '[No text found]'}")

    doc.close()
    return "\n\n".join(chunks)


@st.cache_data(show_spinner="Extracting text with pypdf...")
def extract_with_pypdf(file_bytes: bytes) -> str:
    reader = pypdf.PdfReader(io.BytesIO(file_bytes))
    chunks = []

    for idx, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        chunks.append(f"--- Page {idx + 1} ---\n{text if text else '[No text found]'}")

    return "\n\n".join(chunks)


@st.cache_data(show_spinner="Running OCR on image...")
def extract_from_image(
    file_bytes: bytes,
    enable_preprocess: bool,
    psm: int,
    threshold_value: int,
) -> str:
    image = Image.open(io.BytesIO(file_bytes))
    return run_ocr(image, enable_preprocess, psm, threshold_value) or "[No text detected]"


with st.sidebar:
    st.header("Settings")
    mode = st.radio(
        "Extraction Engine",
        ["PyMuPDF (Recommended)", "pypdf (Text only)", "Image OCR (Tesseract)"],
    )
    use_ocr_fallback = st.checkbox("OCR scanned PDF pages", value=True)
    enable
