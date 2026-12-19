
from langgraph.graph import StateGraph, START, END
from quality_checker import response_quality_checker_node

from state import SupportState

# Import analysis nodes
from nodes import (
    intent_analyzer_node,
    sentimental_analyzer_node,
    priority_analyzer_node
)

# Import Router and Dispatcher
from agents.router import agent_router_node
from agents.dispacher import agent_dispatcher_node


# Create the StateGraph
workflow = StateGraph(SupportState)


# Register all workflow nodes
workflow.add_node("intent_analyzer", intent_analyzer_node)
workflow.add_node("sentimental_analyzer", sentimental_analyzer_node)
workflow.add_node("priority_analyzer", priority_analyzer_node)
workflow.add_node("agent_router", agent_router_node)
workflow.add_node("agent_dispatcher", agent_dispatcher_node)
workflow.add_node("quality_checker", response_quality_checker_node)


# Define workflow execution order
workflow.add_edge(START, "intent_analyzer")

workflow.add_edge("intent_analyzer", "sentimental_analyzer")

workflow.add_edge("sentimental_analyzer", "priority_analyzer")

workflow.add_edge("priority_analyzer", "agent_router")

workflow.add_edge("agent_router", "agent_dispatcher")

workflow.add_edge("agent_dispatcher", "quality_checker")

workflow.add_edge("quality_checker", END)


# Compile the workflow
app = workflow.compile()
