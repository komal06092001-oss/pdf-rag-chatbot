import time

from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings


def get_embeddings():
    return OllamaEmbeddings(
    model="nomic-embed-text"
)

def create_vectorstore(chunks):
    embeddings = get_embeddings()

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vectorstore