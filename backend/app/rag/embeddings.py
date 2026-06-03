# backend/app/rag/embeddings.py
from langchain_community.embeddings import HuggingFaceEmbeddings

def get_embeddings():
    """تحميل نموذج الـ Embeddings متعدد اللغات الذي يفهم العربية والفرنسية والإنجليزية"""
    return HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-base",
        model_kwargs={'device': 'cpu'}
    )