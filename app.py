import io
from PIL import Image
import pypdf
import pymupdf
import pytesseract
import streamlit as st

st.set_page_config(page_title="PDF & OCR Extractor", layout="wide")
st.title("PDF & Image Text / OCR Extractor")
st.caption("Uses PyMuPDF, pypdf, Pillow, and Tesseract OCR")


@st.cache_data(show_spinner="Extracting text with PyMuPDF...")
def extract_with_pymupdf(file_bytes: bytes, enable_ocr: bool) -> str:
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    chunks = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text").strip()

        if not text and enable_ocr:
            pix = page.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text = pytesseract.image_to_string(img).strip()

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
def extract_from_image(file_bytes: bytes) -> str:
    image = Image.open(io.BytesIO(file_bytes))
    return pytesseract.image_to_string(image).strip() or "[No text detected]"


with st.sidebar:
    st.header("Settings")
    mode = st.radio(
        "Extraction Engine",
        ["PyMuPDF (Recommended)", "pypdf (Text only)", "Image OCR (Tesseract)"],
    )
    use_ocr_fallback = st.checkbox("OCR scanned PDF pages", value=True)

uploaded_file = st.file_uploader(
    "Upload a PDF or Image",
    type=["pdf", "png", "jpg", "jpeg", "webp"],
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()

    try:
        if mode == "Image OCR (Tesseract)":
            st.image(file_bytes, caption="Uploaded Image", use_container_width=True)
            result = extract_from_image(file_bytes)
        elif mode == "pypdf (Text only)":
            result = extract_with_pypdf(file_bytes)
        else:
            result = extract_with_pymupdf(file_bytes, use_ocr_fallback)

        st.subheader("Extracted Output")
        st.text_area("Result", value=result, height=400)
        st.download_button(
            label="Download Extracted Text",
            data=result,
            file_name=f"{uploaded_file.name.rsplit('.', 1)[0]}_extracted.txt",
            mime="text/plain",
        )

    except pytesseract.TesseractNotFoundError:
        st.error("Tesseract binary nahi mila. Check karo ki `packages.txt` mein `tesseract-ocr` likha hai aur app reboot hua hai.")
    except Exception as e:
        st.error(f"Error while processing file: {e}")
else:
    st.info("Upar se ek PDF ya image upload karo.")
