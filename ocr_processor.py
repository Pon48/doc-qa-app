import fitz  # PyMuPDF
from rapidocr_onnxruntime import RapidOCR

class ScannedPDFProcessor:
    def __init__(self):
        # Load lightweight ONNX OCR engine once
        self.ocr = RapidOCR()

    def extract_chunks_from_pdf(self, pdf_bytes: bytes, filename: str, chunk_size: int = 500, overlap: int = 100) -> list[dict]:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        chunks = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            # Render PDF page to a high-res PNG image in memory (zoom=2 improves OCR accuracy)
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img_bytes = pix.tobytes("png")

            # Run OCR on the page image
            ocr_result, _ = self.ocr(img_bytes)
            if not ocr_result:
                continue

            # Combine detected text lines into one page string
            page_text = " ".join([line[1] for line in ocr_result])

            # Split page text into overlapping chunks for accurate Q&A
            start = 0
            while start < len(page_text):
                chunk_text = page_text[start : start + chunk_size].strip()
                if chunk_text:
                    chunks.append({
                        "source": filename,
                        "page": page_num + 1,
                        "text": chunk_text
                    })
                start += (chunk_size - overlap)

        doc.close()
        return chunks
