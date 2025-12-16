from graph.state import State
from pydantic import BaseModel,Field
from typing import Literal
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()

class VerificationResult(BaseModel):
    verdict: Literal["SUPPORTED","NOT_SUPPORTED"] = Field(description="Whether the answer is fully supported by the context")
    reason:str = Field(description="Explanation when verdict is NOT_SUPPORTED",default="")

llm = ChatGroq(model = "openai/gpt-oss-20b",api_key=os.getenv("GROQ_API_KEY"))
parser = PydanticOutputParser(pydantic_object=VerificationResult)

def verify_node(state:State):
    """
    Verifies whether the generated answer is supported
    by the retrieved documents.
    """
    
    documents = state["documents"]
    answer = state["answer"]

    context = "\n\n".join(documents)

    verifier_prompt = ChatPromptTemplate.from_template(
    """
    You are a factual verifier.

    Answer:
    {answer}

    Context Documents:
    {context}

    Rules:
    - Every factual claim in the answer must be supported by the context.
    - If even one claim is unsupported, respond NOT_SUPPORTED.
    - If the claim is supported, respond SUPPORTED.
    - Do NOT use outside knowledge.

    {format_instructions}
    """
    )

    chain = verifier_prompt | llm | parser

    result = chain.invoke({
        "answer":answer,
        "context":context,
        "format_instructions":parser.get_format_instructions()
    })

    return{
        "verdict":result.verdict,
        "reason":result.reason
    }