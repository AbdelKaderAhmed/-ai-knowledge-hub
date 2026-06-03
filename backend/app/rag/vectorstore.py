# backend/app/rag/vectorstore.py
from langchain_community.vectorstores import FAISS
import os

def create_vectorstore(chunks, embeddings):
    """إنشاء مستودع متجهات جديد من الـ Chunks الممررة"""
    return FAISS.from_documents(chunks, embeddings)

def save_vectorstore(db, path="data/faiss_db"):
    """حفظ مستودع المتجهات محلياً على القرص الصلب"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    db.save_local(path)

def load_vectorstore(path="data/faiss_db", embeddings=None):
    """تحميل مستودع المتجهات المحفوظ محلياً بأمان"""
    # تفعيل allow_dangerous_deserialization إلزامي في الإصدارات الحديثة لـ FAISS
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)