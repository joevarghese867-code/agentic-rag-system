from langgraph.graph import StateGraph,START,END
from nodes.verify_node import verify_node
from nodes.answer_node import answer_node
from nodes.retriever_node import retriever_node
from nodes.regenerate_node import regenerate_node
from nodes.exit_node import exit_node
from graph.state import State

graph_builder = StateGraph(State)

def verification_router(state: State):
    """
    Decides the next step after verification.
    """
    if state["verdict"] == "SUPPORTED":
        return "end"

    if state["attempts"] >= 2:
        return "exit"

    return "regenerate"


graph_builder.add_node("retriever_node",retriever_node)
graph_builder.add_node("answer_node",answer_node)
graph_builder.add_node("verify_node",verify_node)
graph_builder.add_node("regenerate_node",regenerate_node)
graph_builder.add_node("exit_node",exit_node)

graph_builder.add_edge(START,"retriever_node")
graph_builder.add_edge("retriever_node","answer_node")
graph_builder.add_edge("answer_node","verify_node")

graph_builder.add_conditional_edges(
    "verify_node",
    verification_router,
    {
        "end":END,
        "regenerate":"regenerate_node",
        "exit": "exit_node",
    }

)

graph_builder.add_edge("regenerate_node","verify_node")
graph_builder.add_edge("exit_node",END)

graph = graph_builder.compile()
print(graph.get_graph().draw_mermaid())
