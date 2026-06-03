# frontend/streamlit_app.py
import streamlit as st
import requests
import os

st.set_page_config(page_title="AI Knowledge Hub", page_icon="🏢", layout="wide")

st.title("🏢 AI Knowledge Hub for SMEs")
st.caption("🚀 Powered by Groq LPU & Llama 3.1 (Stage 1 Core MVP)")

BACKEND_URL = "http://127.0.0.1:8000"

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📁 Ingest Enterprise Assets")
    uploaded_file = st.file_uploader("Upload Corporate Document (PDF Only)", type=["pdf"])
    
    if uploaded_file:
        if st.button("Index Document ⚡"):
            with st.spinner("Executing Parsing & Embedding pipeline..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                try:
                    res = requests.post(f"{BACKEND_URL}/upload", files=files)
                    if res.status_code == 200:
                        st.success(res.json()["message"])
                    else:
                        st.error(f"Pipeline Error: {res.json()['detail']}")
                except Exception as e:
                    st.error(f"Failed to communicate with Backend: {e}")

with col2:
    st.subheader("💬 Ask Your Knowledge Base")
    question = st.text_input("Query documents (Supports AR / FR / EN):")
    
    if question:
        with st.spinner("Querying through Groq & Llama-3.1..."):
            try:
                # ─── التعديل الجوهري هنا: إرسال البيانات كـ JSON Body ───
                res = requests.post(f"{BACKEND_URL}/ask", json={"question": question})
                # ────────────────────────────────────────────────────────
                
                if res.status_code == 200:
                    data = res.json()
                    
                    st.markdown("### 🤖 Response")
                    st.write(data["answer"])
                    
                    st.markdown("### 📄 Context & Grounding Citations")
                    if data.get("sources"):
                        for src in data["sources"]:
                            with st.expander(f"Source: {src['source']} — Page {src['page']}"):
                                st.caption("Verbatim Snippet:")
                                st.info(src['content'])
                    else:
                        st.info("No explicit sources returned for this answer.")
                else:
                    st.warning(res.json()['detail'])
            except Exception as e:
                st.error(f"Backend offline: {e}")