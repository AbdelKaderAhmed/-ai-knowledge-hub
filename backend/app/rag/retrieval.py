# backend/app/rag/retrieval.py
def get_retriever(vectorstore):
    """تحويل الـ Vectorstore إلى محرك استرجاع ذكي"""
    return vectorstore.as_retriever(search_kwargs={"k": 5})