# backend/app/rag/loader.py
from langchain_community.document_loaders import PyPDFLoader

def load_pdf(file_path: str):
    """تحميل ملف الـ PDF واستخراج الصفحات والنصوص منها مع الـ Metadata"""
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    return documents