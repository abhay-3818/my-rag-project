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

uploaded_file = st.file_uploader(
    "Upload a PDF or Image",
    type=["pdf", "png", "jpg", "jpeg", "webp"],
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()

    try:
        if mode == "Image OCR (Tesseract)":
            st.image(file_bytes, caption="Uploaded Image", use_container_width=True)
            result = extract_from_image(file_bytes, enable_preprocess, psm, threshold_value)
        elif mode == "pypdf (Text only)":
            result = extract_with_pypdf(file_bytes)
        else:
            result = extract_with_pymupdf(
                file_bytes,
                use_ocr_fallback,
                enable_preprocess,
                dpi,
                psm,
                threshold_value,
            )

        st.subheader("Extracted Output")
        st.text_area("Result", value=result, height=400)
        st.download_button(
            label="Download Extracted Text",
            data=result,
            file_name=f"{uploaded_file.name.rsplit('.', 1)[0]}_extracted.txt",
            mime="text/plain",
        )

    except pytesseract.TesseractNotFoundError:
        st.error("Tesseract binary nahi mila. packages.txt mein tesseract-ocr check karo.")
    except Exception as e:
        st.error(f"Error while processing file: {e}")
else:
    st.info("Upar se ek PDF ya image upload karo.")
