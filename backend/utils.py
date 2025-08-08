import fitz
import docx
from tempfile import NamedTemporaryFile

from fastapi import UploadFile

def extract_text_from_pdf(file: UploadFile) -> str:
    doc = fitz.open(stream=file.file.read(), filetype="pdf")
    text = "\n".join([page.get_text() for page in doc])
    return text

def extract_text_from_docx(file: UploadFile) -> str:
    document = docx.Document(file.file)
    return "\n".join([para.text for para in document.paragraphs])

def extract_text_from_txt(file: UploadFile) -> str:
    return file.file.read().decode('utf-8', errors='ignore')