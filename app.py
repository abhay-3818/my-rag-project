import io
import fitz  # PyMuPDF
from pypdf import PdfReader
from PIL import Image
import pytesseract


def extract_pages_from_pdf(uploaded_file):
    pdf_bytes = uploaded_file.getvalue()
    pages = []

    # 1. PyMuPDF se text nikalne ki koshish
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        for idx, page in enumerate(doc):
            txt = (page.get_text("text") or "").strip()
            if txt:
                pages.append({"page": idx + 1, "text": txt})
        if pages:
            return pages, "PyMuPDF"
    except Exception:
        pass

    # 2. pypdf se backup try
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        for idx, page in enumerate(reader.pages):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append({"page": idx + 1, "text": txt})
        if pages:
            return pages, "pypdf"
    except Exception:
        pass

    # 3. Scanned PDF ke liye OCR (pehla 15 pages taaki timeout na ho)
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        limit = min(len(doc), 15)
        for idx in range(limit):
            pix = doc[idx].get_pixmap(dpi=150)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            txt = pytesseract.image_to_string(img).strip()
            if txt:
                pages.append({"page": idx + 1, "text": txt})
        if pages:
            return pages, f"OCR ({limit} pages)"
    except Exception as err:
        return [], f"Error: {err}"

    return [], "Text nahi mila"
