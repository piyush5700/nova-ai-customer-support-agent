
from state import SupportState


# Step 1: Select the appropriate specialist
def agent_router_node(state: SupportState) -> dict:

    intent = state["intent"]

    routing_map = {
        "Billing": "billing_agent",
        "Technical": "technical_agent",
        "Account": "account_agent",
        "Cancellation": "cancellation_agent",
        "General Inquiry": "general_agent"
    }

    selected_agent = routing_map.get(
        intent,
        "general_agent"
    )

    return {
        "selected_agent": selected_agent
    }


# Step 2: Tell LangGraph which agent to execute
def route_to_agent(state: SupportState) -> str:

    return state["selected_agent"]
