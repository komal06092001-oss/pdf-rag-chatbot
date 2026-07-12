from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from prompt import prompt
import os
from dotenv import load_dotenv
load_dotenv()


groq_api_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key = groq_api_key
)

parser = StrOutputParser()

def ask_question(vectorstore, question):

    retriever = vectorstore.as_retriever(
        search_kwargs={"k":3}
    )

    docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    chain = prompt | llm | parser

    response = chain.invoke({
        "context":context,
        "question":question
    })

    return response