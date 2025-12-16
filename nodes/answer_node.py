from graph.state import State
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()
llm = ChatGroq(model = "openai/gpt-oss-20b",api_key=os.getenv("GROQ_API_KEY"))

def answer_node(state:State):
    """
    Generates an answer using ONLY the retrieved documents
    stored in the graph state.
    """

    query = state['query']
    documents = state["documents"]
    context = "\n\n".join(documents)

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system",
             """You are a question-answering assistant.

                Answer the user question using ONLY the information provided in the context below.
                - Do not use prior knowledge.
                - Do not make assumptions.
                - If the context does not contain enough information, say:
                "Insufficient information in the provided documents."

                Context:
                {context}
                """),
               ("user","{query}") 
        ]
    )

    chain = prompt | llm | StrOutputParser()

    response = chain.invoke({
        "context":context,
        "query":query
    })

    return {
        "answer":response
    }