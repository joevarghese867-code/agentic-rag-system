from rag_pipeline import create_vectorstore,load_vectorstore
from graph.state import State

def retriever_node(state: State):
    """
    Retrieves relevant documents from the vector database
    and stores them in the graph state.
    """

    query = state['query']
    session_id = state["session_id"]
    
    persist_directory = f"./chroma_db/{session_id}"
    vectorstore = load_vectorstore(persist_directory)


    retriever = vectorstore.as_retriever(
        search_type = "mmr",
        search_kwargs = {"k":5,"fetch_k":20}
    )

    docs = retriever.invoke(query)

    documents = [doc.page_content for doc in docs]

    return {
        "documents":documents,
        "attempts":0
    }