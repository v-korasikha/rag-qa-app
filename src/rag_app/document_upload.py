from dataclasses import dataclass

import streamlit as st


@dataclass(frozen=True)
class UploadedPdf:
    name: str
    content: bytes


def upload_files() -> list[UploadedPdf]:
    selected_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )
    return [
        UploadedPdf(name=uploaded_file.name, content=uploaded_file.getvalue())
        for uploaded_file in selected_files or []
    ]
