from graph.state import State
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()
llm = ChatGroq(model = "openai/gpt-oss-20b",api_key=os.getenv("GROQ_API_KEY"))

def regenerate_node(state: State):
    """
    Regenerates an answer using ONLY the retrieved documents,
    guided by verifier feedback.
    """

    query = state["query"]
    documents = state["documents"]
    reason = state["reason"]
    attempts = state["attempts"]

    context = "\n\n".join(documents)

    regenerate_prompt = ChatPromptTemplate.from_template(
    """
    Your previous answer was NOT fully supported by the provided documents.

    Reason:
    {reason}

    Rewrite the answer using ONLY the information explicitly stated
    in the context below.

    Rules:
    - Do NOT add new facts.
    - Do NOT use external knowledge.
    - Remove or rephrase unsupported claims.
    - If the context does not contain sufficient information, respond with:
      "Insufficient information in the provided documents."

    Context:
    {context}

    Question:
    {query}

    Rewritten Answer:
    """
    )

    chain = regenerate_prompt | llm | StrOutputParser()

    result = chain.invoke({
        "reason":reason,
        "context":context,
        "query":query

    })

    return{
        "answer":result,
        "attempts":attempts+1
    }