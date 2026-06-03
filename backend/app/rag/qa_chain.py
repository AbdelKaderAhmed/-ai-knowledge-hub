# backend/app/rag/qa_chain.py
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def create_qa_chain(retriever):
    """بناء خط معالجة RAG باستخدام نموذج حديث ومستقر مدعوم من Groq"""
    
    # تحديث اسم النموذج هنا إلى النموذج البديل والمستقر لعام 2026
    llm = ChatGroq(
        model="llama-3.1-8b-instant", 
        temperature=0,
        max_retries=2,
    )
    
    system_prompt = (
        "You are an elite AI Knowledge Assistant for an enterprise SME.\n"
        "Use the following pieces of retrieved context to answer the question.\n"
        "If you don't know the answer, state honestly that the information is not available.\n"
        "Always respond in the same language as the user's question (Arabic, French, or English).\n\n"
        "Context:\n"
        "{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain