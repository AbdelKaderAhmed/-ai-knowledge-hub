# backend/app/rag/splitter.py
from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(docs):
    """تقسيم المستندات الكبيرة إلى أجزاء أصغر لسهولة معالجتها واسترجاعها"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        is_separator_regex=False,
    )
    return splitter.split_documents(docs)