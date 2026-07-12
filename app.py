import os
import tempfile
import streamlit as st

from pdf_loader import load_pdf
from splitter import split_documents
from vectorstore import create_vectorstore
from prompt import prompt
from ragchain import ask_question

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄",
    layout="wide"
)

st.title("📄 PDF RAG Chatbot")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type="pdf"
)

if uploaded_file is not None and st.session_state.vectorstore is None:

    with st.spinner("Processing PDF... Please wait."):

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as tmp:

            tmp.write(uploaded_file.read())
            pdf_path = tmp.name

        docs = load_pdf(pdf_path)

        chunks = split_documents(docs)

        vectorstore = create_vectorstore(chunks)
        st.session_state.vectorstore = vectorstore

        os.remove(pdf_path)

    st.success("✅ PDF processed successfully! You can now ask questions.")

if st.session_state.vectorstore:

    question = st.chat_input("Ask a question about the PDF...")

    if question:
        st.session_state.chat_history.append(
            {
                "role": "user",
                "message": question
            }
        )

        with st.spinner("Thinking..."):

            answer = ask_question(
                st.session_state.vectorstore,
                question
            )

        # Store assistant response
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "message": answer
            }
        )

for chat in st.session_state.chat_history:

    with st.chat_message(chat["role"]):
        st.markdown(chat["message"])

st.divider()

if st.button("🔄 Upload New PDF"):

    st.session_state.vectorstore = None
    st.session_state.chat_history = []

    st.rerun()