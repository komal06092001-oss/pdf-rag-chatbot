from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template("""
You are an AI assistant.

Answer ONLY from the provided context.

If the answer is not available in the context, reply

"I couldn't find that information in the uploaded PDF."

Context:
{context}

Question:
{question}
""")