import time
import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
load_dotenv()

def get_embeddings():
   return GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

def create_vectorstore(chunks):
    embeddings = get_embeddings()

    batch_size = 15  # stay safely under the 100/minute free-tier limit
    vectorstore = None

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]

        if vectorstore is None:
            vectorstore = FAISS.from_documents(batch, embeddings)
        else:
            vectorstore.add_documents(batch)

        if i + batch_size < len(chunks):
            time.sleep(15)

    return vectorstore