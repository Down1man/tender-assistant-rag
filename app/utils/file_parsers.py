from typing import Optional
from pypdf import PdfReader
import docx
import io

def extract_text_from_file(filename: str, raw_bytes: bytes) -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            texts = []
            for p in reader.pages:
                texts.append(p.extract_text() or "")
            return "\n".join(texts)
        except Exception:
            return ""
    if lower.endswith(".docx"):
        try:
            doc = docx.Document(io.BytesIO(raw_bytes))
            texts = [p.text for p in doc.paragraphs]
            return "\n".join(texts)
        except Exception:
            return ""
    # fallback: treat as text
    try:
        return raw_bytes.decode("utf-8", errors="ignore")
    except Exception:
        return ""
