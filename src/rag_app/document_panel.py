import streamlit as st
from openai import OpenAIError
from pypdf.errors import FileNotDecryptedError, PdfReadError

from rag_app.document_upload import UploadedPdf
from rag_app.embeddings import embed_texts
from rag_app.pdf_reader import extract_pdf_pages
from rag_app.text_chunker import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    TextChunk,
    chunk_page,
)
from rag_app.vector_store import save_embeddings_to_DB


def render_uploaded_documents(uploaded_files: list[UploadedPdf]) -> None:
    if not uploaded_files:
        return

    st.caption(f"Extracting text from {len(uploaded_files)} PDF file(s).")
    chunks_to_embed: list[TextChunk] = []

    for uploaded_file in uploaded_files:
        with st.expander(uploaded_file.name):
            try:
                pages = extract_pdf_pages(uploaded_file.content)
            except FileNotDecryptedError:
                st.error("This PDF is password-protected and cannot be read.")
                continue
            except PdfReadError as error:
                st.error(f"Could not read this PDF: {error}")
                continue

            st.caption(f"{len(pages)} page(s)")
            for page_number, page_text in enumerate(pages, start=1):
                with st.expander(f"Page {page_number}"):
                    if page_text.strip():
                        st.text(page_text)
                        chunks = chunk_page(
                            page_text,
                            source=uploaded_file.name,
                            page_number=page_number,
                        )
                        chunks_to_embed.extend(chunks)
                        st.caption(
                            f"{len(chunks)} chunk(s), up to "
                            f"{DEFAULT_CHUNK_SIZE} characters each, with "
                            f"{DEFAULT_CHUNK_OVERLAP} characters of overlap."
                        )
                        for chunk_number, chunk in enumerate(chunks, start=1):
                            with st.expander(f"Chunk {chunk_number}"):
                                st.text(chunk.text)
                                st.caption(
                                    f"Source: {chunk.source}, "
                                    f"page {chunk.page_number}"
                                )
                    else:
                        st.info(
                            "No extractable text on this page. It may be a "
                            "scanned image; OCR is not supported yet."
                        )

    if chunks_to_embed:
        st.divider()
        st.caption(
            "Indexing sends the chunk text to OpenAI and saves the vectors, "
            "text, and source details in your local Chroma database."
        )
        if st.button("Index selected PDFs"):
            try:
                vectors = embed_texts([chunk.text for chunk in chunks_to_embed])
                stored_count = save_embeddings_to_DB(chunks_to_embed, vectors)
            except ValueError as error:
                st.error(str(error))
            except OpenAIError as error:
                st.error(f"OpenAI could not generate embeddings: {error}")
            else:
                st.success(f"Saved {stored_count} chunks to the local vector store.")
                st.write(f"Vector dimensions: {len(vectors[0])}")
