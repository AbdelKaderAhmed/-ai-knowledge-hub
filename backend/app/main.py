# backend/app/main.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import os
import shutil
from dotenv import load_dotenv

# شحن المتغيرات البيئية فوراً
load_dotenv()

from app.rag.loader import load_pdf
from app.rag.splitter import split_documents
from app.rag.embeddings import get_embeddings
from app.rag.vectorstore import create_vectorstore, save_vectorstore, load_vectorstore
from app.rag.retrieval import get_retriever
from app.rag.qa_chain import create_qa_chain

app = FastAPI(title="AI Knowledge Hub Backend", version="1.0.0")

UPLOAD_DIR = "data/uploads"
DB_PATH = "data/faiss_db"
os.makedirs(UPLOAD_DIR, exist_ok=True)

vectorstore = None
qa_chain = None

# نموذج التحقق من البيانات لمنع خطأ الـ 500 في FastAPI
class QuestionRequest(BaseModel):
    question: str

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    global vectorstore, qa_chain
    try:
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        print(f"📦 Processing file: {file.filename}")
        docs = load_pdf(file_path)
        chunks = split_documents(docs)
        
        embeddings = get_embeddings()
        vectorstore = create_vectorstore(chunks, embeddings)
        save_vectorstore(vectorstore, DB_PATH)
        
        # إعادة بناء الـ Chain فوراً بعد الرفع
        retriever = get_retriever(vectorstore)
        qa_chain = create_qa_chain(retriever)
        
        print("✨ Indexing complete and QA chain ready!")
        return {"message": f"File '{file.filename}' processed and indexed smoothly."}
    except Exception as e:
        print(f"❌ Upload Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask")
def ask_question(payload: QuestionRequest):
    global vectorstore, qa_chain
    
    # قراءة النص المرسل من الـ Payload
    question = payload.question
    print(f"❓ Received Question: {question}")
    
    if qa_chain is None and os.path.exists(DB_PATH):
        try:
            print("🔄 Loading existing FAISS DB and Chain from disk...")
            embeddings = get_embeddings()
            vectorstore = load_vectorstore(DB_PATH, embeddings)
            retriever = get_retriever(vectorstore)
            qa_chain = create_qa_chain(retriever)
        except Exception as e:
            print(f"❌ Failed to load DB on startup: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    if qa_chain is None:
        raise HTTPException(status_code=400, detail="The knowledge base is empty. Please upload a PDF first.")
    
    try:
        # 1. استرجاع المستندات ذات الصلة
        retriever = get_retriever(vectorstore)
        retrieved_docs = retriever.invoke(question)
        
        # 2. توليد الإجابة من السلسلة الذكية
        answer_text = qa_chain.invoke(question)
        
        # 3. صياغة المصادر
        sources = []
        for doc in retrieved_docs:
            sources.append({
                "page": doc.metadata.get("page", 0) + 1,
                "source": os.path.basename(doc.metadata.get("source", "Unknown Document")),
                "content": doc.page_content[:250] + "..."
            })
            
        return {
            "answer": answer_text,
            "sources": sources
        }
    except Exception as e:
        print(f"❌ Execution Error in /ask: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))