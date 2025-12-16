from typing import TypedDict,List

class State(TypedDict):
    query:str
    documents: List[str]
    answer: str
    verdict: str
    reason: str
    attempts: int
    session_id:str
