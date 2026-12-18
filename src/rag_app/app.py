import streamlit as st

from rag_app.document_upload import upload_files
from rag_app.document_panel import render_uploaded_documents
from rag_app.search_panel import render_search_panel

st.set_page_config(page_title="PDF RAG Learning App")
st.title("PDF RAG Learning App")
st.write(
    "Upload PDFs to inspect extracted text and chunks. Vector search and LLM "
    "answers will be added in later steps."
)

render_uploaded_documents(upload_files())
render_search_panel()
