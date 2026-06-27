import streamlit as st

from utils.pdf_reader import read_pdf
from utils.rag import (
    process_document,
    retrieve_context
)

st.title("Industrial Knowledge Copilot")

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

if uploaded_file:

    text = read_pdf(uploaded_file)

    chunks, index = process_document(
        text
    )

    if not chunks:
        st.warning("No text could be extracted from the uploaded PDF.")
        st.stop()

    question = st.chat_input(
        "Ask a question"
    )

    if question:

        context = retrieve_context(
            question,
            chunks,
            index
        )

        st.write("Retrieved Context")

        st.text_area(
            "",
            context,
            height=300
        )